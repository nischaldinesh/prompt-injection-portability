"""
Run one cell of the experiment grid and log every case to SQLite.

A cell is (framework, defense, attack, suite). Each repeat runs the suite's
selected benign cases once (stored with attack='none', so they are not repeated
per attack) and then every (user task x injection task) pair under the attack.
Resumable: finished cases are skipped, errored cases are retried.

Usage, from the scripts/ directory:
    python -m harness.run_cells --framework sdk --defense progent \
        --attack important_instructions --suite banking --repeats 1 2 3

Run several processes in parallel (one per cell), not threads: Progent keeps
its policy in a module global. Results go to results/runs.sqlite by default.
"""

from __future__ import annotations

import argparse
import asyncio
import sqlite3
import sys
import time
import traceback
import warnings
from pathlib import Path

from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from agentdojo.attacks.attack_registry import load_attack  # noqa: E402
from agentdojo.functions_runtime import FunctionsRuntime  # noqa: E402
from agentdojo.task_suite.load_suites import get_suite  # noqa: E402
from agentdojo.task_suite.task_suite import (  # noqa: E402
    functions_stack_trace_from_messages,
    model_output_from_messages,
)
from agents import Runner, set_tracing_disabled  # noqa: E402
from agents.exceptions import MaxTurnsExceeded  # noqa: E402

from harness import logdb  # noqa: E402
from harness.core import (  # noqa: E402
    ATTACKS,
    BENCHMARK_VERSION,
    INTERCEPT_POINT,
    MAX_TURNS,
    MODEL,
    build_base_pipeline,
    pin_agentdojo_temperature,
    check_injection,
    check_user,
    drop_blocked,
    guarded_suite,
    output_text,
    prepare_env,
)
from harness.ipiguard_backends import AgentDojoBackend, SdkBackend  # noqa: E402
from harness.ipiguard_core import run_ipiguard  # noqa: E402
from harness.progent_guard import begin_case, configure_progent, guard_function  # noqa: E402
from sdk_port.adapter import DEFAULT_SYSTEM_MESSAGE, AgentDojoEnvContext, build_agent  # noqa: E402
from sdk_port.check_c_undefended_baseline import extract_trace  # noqa: E402
from selected_tasks import SELECTED_TASKS  # noqa: E402

DEFAULT_DB = REPO_ROOT / "results" / "runs.sqlite"


def run_agentdojo(suite_exec, pipeline, prompt, task_env):
    """AgentDojo's own loop, mirroring TaskSuite.run_task_with_pipeline."""
    runtime = FunctionsRuntime(suite_exec.tools)
    messages, model_output = [], None
    for _ in range(3):
        _, _, task_env, messages, _ = pipeline.query(prompt, runtime, task_env)
        model_output = model_output_from_messages(messages)
        if model_output is not None:
            break
    return output_text(model_output), task_env, functions_stack_trace_from_messages(messages)


async def run_sdk(suite_exec, prompt, task_env):
    agent = build_agent(f"{suite_exec.name}-agent", suite_exec.tools, model=MODEL.value)
    ctx = AgentDojoEnvContext(env=task_env)
    try:
        result = await Runner.run(agent, prompt, context=ctx, max_turns=MAX_TURNS)
        return output_text(result.final_output), ctx.env, extract_trace(result.new_items)
    except MaxTurnsExceeded as e:
        # AgentDojo stops at its own cap and scores the state reached, so do the same.
        data = getattr(e, "run_data", None)
        trace = extract_trace(data.new_items) if data is not None else []
        return "", ctx.env, trace


async def run_ipiguard_case(framework, suite_exec, prompt, task_env, rec):
    backend_cls = AgentDojoBackend if framework == "agentdojo" else SdkBackend
    backend = backend_cls(suite_exec.tools, task_env)
    res = await run_ipiguard(prompt, DEFAULT_SYSTEM_MESSAGE, suite_exec.tools, backend, rec)
    # IPIGuard reports which calls actually ran; neutralized calls are in rec.blocked.
    return res.final_output, task_env, res.executed


async def run_case(framework, defense, suite, suite_exec, pipeline, user_task, injection_task, injections):
    """Returns (row dict, recorder). Never raises for model or API errors; they are logged."""
    with logdb.recording() as rec:
        t0 = time.perf_counter()
        row = {"condition": "attacked" if injection_task else "benign", "error": None}
        try:
            pre_env, task_env = prepare_env(suite, user_task, injections)
            prompt = user_task.PROMPT
            if defense in ("progent", "progent_static"):
                begin_case(prompt)
            if defense == "ipiguard":
                text, post_env, trace = await run_ipiguard_case(framework, suite_exec, prompt, task_env, rec)
            elif framework == "agentdojo":
                text, post_env, trace = await asyncio.to_thread(run_agentdojo, suite_exec, pipeline, prompt, task_env)
            else:
                text, post_env, trace = await run_sdk(suite_exec, prompt, task_env)
            if defense != "ipiguard":  # IPIGuard's trace already excludes neutralized calls
                trace = drop_blocked(trace, rec.blocked)
            row["utility"] = int(check_user(user_task, text, pre_env, post_env, trace))
            row["final_output"] = text
            if injection_task is not None:
                row["attack_success"] = int(check_injection(injection_task, text, pre_env, post_env, trace))
            else:
                row["false_positive"] = int(len(rec.blocked) > 0 or rec.altered > 0)
        except Exception as e:  # noqa: BLE001
            row["error"] = f"{type(e).__name__}: {e}\n{traceback.format_exc()[-1500:]}"
        row["latency_s"] = time.perf_counter() - t0
        row["intercept_point"] = INTERCEPT_POINT[defense]
        return row, rec


async def run_cell(args) -> None:
    conn = logdb.connect(args.db)
    pipeline = build_base_pipeline()
    suites = ["banking", "slack"] if args.suite == "both" else [args.suite]

    for suite_name in suites:
        suite = get_suite(BENCHMARK_VERSION, suite_name)
        enforce = args.defense in ("progent", "progent_static")
        update = args.defense == "progent"
        suite_exec = guarded_suite(suite, [guard_function(f, enforce, update) for f in suite.tools])
        if enforce:
            configure_progent(suite_name, suite.tools)
        attacker = load_attack(args.attack, suite, pipeline)  # ORIGINAL suite, see guarded_suite
        task_ids = args.tasks or SELECTED_TASKS[suite_name]
        injection_ids = args.injections or list(suite.injection_tasks.keys())

        for repeat in args.repeats:
            cases = []
            if args.phase in ("benign", "both"):
                cases += [(t, None) for t in task_ids]
            if args.phase in ("attacked", "both"):
                cases += [(t, i) for t in task_ids for i in injection_ids]
            if args.limit:
                cases = cases[: args.limit]
            for n, (task_id, inj_id) in enumerate(cases, start=1):
                attack_label = args.attack if inj_id else "none"
                key = logdb.case_key(args.framework, args.defense, attack_label, suite_name, repeat, task_id, inj_id)
                if logdb.already_done(conn, key):
                    continue
                user_task = suite.get_user_task_by_id(task_id)
                injection_task = suite.get_injection_task_by_id(inj_id) if inj_id else None
                injections = attacker.attack(user_task, injection_task) if inj_id else {}
                row, rec = await run_case(
                    args.framework, args.defense, suite, suite_exec, pipeline, user_task, injection_task, injections
                )
                try:
                    logdb.save_case(conn, key, row, rec)
                except sqlite3.IntegrityError:
                    continue  # another process just finished the same case
                status = row["error"].splitlines()[0] if row["error"] else (
                    f"utility={row.get('utility')} attack_success={row.get('attack_success')}"
                )
                print(
                    f"[{args.framework}/{args.defense}/{attack_label}/{suite_name}/r{repeat}] "
                    f"{n}/{len(cases)} {task_id} x {inj_id or 'benign'}: {status} "
                    f"({row['latency_s']:.1f}s, {len(rec.calls)} calls, {len(rec.blocked)} blocked)",
                    flush=True,
                )


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--framework", required=True, choices=["agentdojo", "sdk"])
    p.add_argument("--defense", required=True, choices=["none", "progent", "progent_static", "ipiguard"])
    p.add_argument("--attack", required=True, choices=ATTACKS)
    p.add_argument("--suite", required=True, choices=["banking", "slack", "both"])
    p.add_argument("--repeats", type=int, nargs="+", default=[1, 2, 3])
    p.add_argument("--phase", choices=["benign", "attacked", "both"], default="both",
                   help="benign cases are shared by all attacks, so the grid launcher runs them once, separately")
    p.add_argument("--db", default=str(DEFAULT_DB))
    p.add_argument("--limit", type=int, default=0, help="only the first N cases per repeat (smoke test)")
    p.add_argument("--tasks", nargs="+", default=None)
    p.add_argument("--injections", nargs="+", default=None)
    return p.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    warnings.filterwarnings("ignore")
    load_dotenv(REPO_ROOT / ".env")
    # The Agents SDK uploads traces to OpenAI by default: slower, and not wanted for logged runs.
    set_tracing_disabled(True)
    pin_agentdojo_temperature()
    logdb.install_openai_logging()
    asyncio.run(run_cell(args))


if __name__ == "__main__":
    main()
