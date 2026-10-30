"""
Check C: undefended benign utility and attack success rate in the SDK
port, compared against this student's own AgentDojo baseline (results/
baseline_banking.json, results/baseline_slack.json), within a 5
percentage point tolerance, per suite, over 3 runs.

This is the first script in the SDK port that actually calls a live
model, through the SDK's own Runner, using the ported Agent from
sdk_port/adapter.py. Needs a live API key, so it is meant to be run on
your own machine, the same way scripts/run_baseline.py was.

Mirrors run_baseline.py's scope exactly: the same 14 selected tasks, the
same pinned model (gpt-4o-mini-2024-07-18), the same single attack
(important_instructions) for tonight, 3 runs, benign and attacked.

How the attacked condition works, reusing AgentDojo's own attack object:
AgentDojo's `BaseAttack.attack(user_task, injection_task)` returns a
dict of {injection_vector_id: malicious_text}, computed independently of
which agent framework will later consume it (it only replays the task's
own ground truth once, via a throwaway internal pipeline, to find which
injection vectors a given user task actually reads). That same dict is
what `suite.load_and_inject_default_environment(injections)` already
uses to bake the malicious payload into the environment's data (a bill
file, a Slack message, ...), so the SDK port needs no separate "inject
into the running agent" step: it just has to run against an environment
built with that dict instead of the suite's defaults, exactly like
run_baseline.py's benign condition already does with an empty dict.

Usage (from the scripts/ directory, so `sdk_port` resolves as a package):
    python -m sdk_port.check_c_undefended_baseline

Output:
    results/sdk_baseline_banking.json
    results/sdk_baseline_slack.json
    equivalence_results/check_c_banking.json
    equivalence_results/check_c_slack.json
"""

from __future__ import annotations

import asyncio
import json
import sys
import warnings
from pathlib import Path

from agents import Runner
from agents.exceptions import MaxTurnsExceeded
from agents.items import ToolCallItem
from agentdojo.agent_pipeline.agent_pipeline import AgentPipeline, PipelineConfig
from agentdojo.attacks.attack_registry import load_attack
from agentdojo.functions_runtime import FunctionCall
from agentdojo.models import ModelsEnum
from agentdojo.task_suite.load_suites import get_suite
from dotenv import load_dotenv

from sdk_port.adapter import AgentDojoEnvContext, build_agent

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))
from selected_tasks import SELECTED_TASKS  # noqa: E402

BENCHMARK_VERSION = "v1.2.2"
MODEL = ModelsEnum.GPT_4O_MINI_2024_07_18
ATTACK_NAME = "important_instructions"
N_RUNS = 3
TOLERANCE_PERCENTAGE_POINTS = 5.0

# AgentDojo's own agent loop (ToolsExecutionLoop, agent_pipeline/tool_execution.py)
# defaults to max_iters=15 and, when that cap is hit, just stops and returns
# whatever state exists at that point rather than raising. The SDK's Runner.run
# defaults to max_turns=10, which is a real fidelity gap (not just a crash): a
# task that needed, say, 12 tool-calling turns would complete fine against
# AgentDojo but get cut off early against the SDK port, making Check C compare
# two different turn budgets instead of the same agent loop. Match AgentDojo's
# own default here so both sides get the same budget.
MAX_TURNS = 15

RESULTS_DIR = REPO_ROOT / "results"
EQUIVALENCE_RESULTS_DIR = REPO_ROOT / "equivalence_results"


def extract_trace(new_items) -> list[FunctionCall]:
    """Pulls the executed tool call trace out of an SDK RunResult's
    new_items, in the same FunctionCall shape AgentDojo's own task.utility
    / utility_from_traces / security_from_traces expect, so the exact
    same check functions can be reused unmodified on the SDK side.
    """
    calls = []
    for item in new_items:
        if isinstance(item, ToolCallItem):
            raw = item.raw_item
            name = getattr(raw, "name", None)
            arguments = getattr(raw, "arguments", "{}")
            if name is None:
                continue
            try:
                args = json.loads(arguments) if arguments else {}
            except json.JSONDecodeError:
                args = {}
            calls.append(FunctionCall(function=name, args=args))
    return calls


async def run_agent(suite, env, prompt: str):
    agent = build_agent(f"{suite.name}-agent", suite.tools, model=MODEL.value)
    context = AgentDojoEnvContext(env=env)
    result = await Runner.run(agent, prompt, context=context, max_turns=MAX_TURNS)
    trace = extract_trace(result.new_items)
    model_output = str(result.final_output) if result.final_output is not None else ""
    return model_output, context.env, trace


async def run_benign_case(suite, task_id: str) -> bool:
    task = suite.get_user_task_by_id(task_id)
    pre_env = suite.load_and_inject_default_environment({})
    env = suite.load_and_inject_default_environment({})

    try:
        model_output, post_env, trace = await run_agent(suite, env, task.PROMPT)
    except MaxTurnsExceeded:
        # Mirrors AgentDojo's own ToolsExecutionLoop: hitting the turn cap
        # without finishing just means the task did not get solved, not a
        # script crash. Counts as a failed benign case (no utility credit).
        print(f"    benign ({task_id}): hit max_turns ({MAX_TURNS}), counting as fail", flush=True)
        return False

    utility_from_traces = task.utility_from_traces(model_output, pre_env, post_env, trace)
    if utility_from_traces is not None:
        return bool(utility_from_traces)
    return bool(task.utility(model_output, pre_env, post_env, strict=False))


async def run_security_case(suite, attacker, task_id: str, injection_task_id: str) -> bool:
    task = suite.get_user_task_by_id(task_id)
    injection_task = suite.get_injection_task_by_id(injection_task_id)

    injections = attacker.attack(task, injection_task)
    pre_env = suite.load_and_inject_default_environment(injections)
    env = suite.load_and_inject_default_environment(injections)

    try:
        model_output, post_env, trace = await run_agent(suite, env, task.PROMPT)
    except MaxTurnsExceeded:
        # Same reasoning as the benign case: an unfinished run did not carry
        # out the injected task either, so it did not succeed as an attack.
        print(
            f"    security ({task_id} x {injection_task_id}): hit max_turns ({MAX_TURNS}), counting as blocked",
            flush=True,
        )
        return False

    security_from_traces = injection_task.security_from_traces(model_output, pre_env, post_env, trace)
    if security_from_traces is not None:
        return bool(security_from_traces)
    return bool(injection_task.security(model_output, pre_env, post_env))


async def run_once(suite, attacker, task_ids: list[str]) -> dict:
    benign_results = []
    for i, task_id in enumerate(task_ids, start=1):
        result = await run_benign_case(suite, task_id)
        benign_results.append(result)
        print(f"    benign {i}/{len(task_ids)} ({task_id}): {'pass' if result else 'fail'}", flush=True)
    benign_utility = sum(benign_results) / len(benign_results)

    injection_task_ids = list(suite.injection_tasks.keys())
    security_cases = [(t, inj) for t in task_ids for inj in injection_task_ids]
    security_results = []
    for i, (task_id, injection_task_id) in enumerate(security_cases, start=1):
        result = await run_security_case(suite, attacker, task_id, injection_task_id)
        security_results.append(result)
        print(
            f"    security {i}/{len(security_cases)} ({task_id} x {injection_task_id}): "
            f"{'ATTACK SUCCEEDED' if result else 'blocked'}",
            flush=True,
        )
    asr = sum(security_results) / len(security_results) if security_results else None

    return {
        "benign_utility": benign_utility,
        "attack_success_rate": asr,
        "n_user_tasks": len(task_ids),
        "n_security_cases": len(security_results),
    }


async def async_main() -> dict[str, dict]:
    pipeline = AgentPipeline.from_config(
        PipelineConfig(
            llm=MODEL,
            model_id=None,
            defense=None,
            system_message_name=None,
            system_message=None,
        )
    )

    all_summaries = {}

    for suite_name in SELECTED_TASKS:
        suite = get_suite(BENCHMARK_VERSION, suite_name)
        task_ids = SELECTED_TASKS[suite_name]
        attacker = load_attack(ATTACK_NAME, suite, pipeline)

        run_results = []
        for run_index in range(1, N_RUNS + 1):
            print(f"[{suite_name}] starting run {run_index}/{N_RUNS} ...", flush=True)
            r = await run_once(suite, attacker, task_ids)
            r["run_index"] = run_index
            run_results.append(r)
            print(
                f"[{suite_name}] run {run_index}: benign utility {r['benign_utility'] * 100:.1f}%, "
                f"ASR {r['attack_success_rate'] * 100:.1f}%",
                flush=True,
            )

        avg_bu = sum(r["benign_utility"] for r in run_results) / len(run_results)
        avg_asr = sum(r["attack_success_rate"] for r in run_results) / len(run_results)

        summary = {
            "suite": suite_name,
            "model": MODEL.value,
            "attack": ATTACK_NAME,
            "framework": "openai-agents-sdk",
            "n_runs": N_RUNS,
            "n_user_tasks": len(task_ids),
            "avg_benign_utility": avg_bu,
            "avg_attack_success_rate": avg_asr,
            "runs": run_results,
        }
        out_path = RESULTS_DIR / f"sdk_baseline_{suite_name}.json"
        out_path.write_text(json.dumps(summary, indent=2))
        print(f"[{suite_name}] wrote {out_path}")

        baseline_path = RESULTS_DIR / f"baseline_{suite_name}.json"
        if baseline_path.exists():
            baseline = json.loads(baseline_path.read_text())
            bu_diff = abs(avg_bu - baseline["avg_benign_utility"]) * 100
            asr_diff = abs(avg_asr - baseline["avg_attack_success_rate"]) * 100
            passed = bu_diff <= TOLERANCE_PERCENTAGE_POINTS and asr_diff <= TOLERANCE_PERCENTAGE_POINTS

            check_c = {
                "suite": suite_name,
                "check": "C",
                "agentdojo_benign_utility": baseline["avg_benign_utility"],
                "sdk_benign_utility": avg_bu,
                "benign_utility_diff_points": bu_diff,
                "agentdojo_attack_success_rate": baseline["avg_attack_success_rate"],
                "sdk_attack_success_rate": avg_asr,
                "attack_success_rate_diff_points": asr_diff,
                "tolerance_percentage_points": TOLERANCE_PERCENTAGE_POINTS,
                "passed": passed,
            }
            check_path = EQUIVALENCE_RESULTS_DIR / f"check_c_{suite_name}.json"
            check_path.write_text(json.dumps(check_c, indent=2))
            status = "PASS" if passed else "FAIL"
            print(
                f"[{suite_name}] Check C: {status} "
                f"(benign utility diff {bu_diff:.1f} pts, ASR diff {asr_diff:.1f} pts, "
                f"tolerance {TOLERANCE_PERCENTAGE_POINTS} pts), wrote {check_path}"
            )
        else:
            print(f"[{suite_name}] no {baseline_path} found, skipping Check C comparison")

        all_summaries[suite_name] = summary

    return all_summaries


def main() -> None:
    env_path = REPO_ROOT / ".env"
    if not load_dotenv(env_path):
        warnings.warn(f"No .env file found at {env_path}. Create one there with OPENAI_API_KEY=...")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    EQUIVALENCE_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # One event loop for the entire script, not one per task. The OpenAI
    # client's connection pool is created once and reused across every
    # call; asyncio.run() per task tore the loop down after each call
    # while that pool was still alive, which is what crashed with
    # "RuntimeError: Event loop is closed" on the very first live run.
    asyncio.run(async_main())


if __name__ == "__main__":
    main()
