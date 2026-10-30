"""
Check B: a scripted, non LLM reference run produces an identical final
environment state in both frameworks.

No model is called here at all; the point is to isolate the tool
execution layer from the agent reasoning layer. For each selected task,
this script takes AgentDojo's own ground truth function call trace
(task.ground_truth(environment), the same trace recorded in
ref_states/agentdojo_<suite>_snapshot.json by Check A) and replays it
twice, starting from two separately constructed but identical copies of
the suite's default environment:

  1. Through AgentDojo's own FunctionsRuntime.run_function (the reference
     execution).
  2. Through the ported SDK FunctionTool.on_invoke_tool (the port's
     execution), using the exact same adapter Check C will run under a
     live model.

If both paths produce the same final environment state, and AgentDojo's
own utility() check agrees the ground truth actually solves the task,
the port's tool execution layer is verified independent of whether the
SDK's agent loop reasons about it the same way. A model only enters the
picture again in Check C.

Usage:
    python -m sdk_port.check_b_reference_replay --suite banking --suite slack
(run from the scripts/ directory, so `sdk_port` resolves as a package)
"""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

from agentdojo.functions_runtime import FunctionsRuntime
from agentdojo.task_suite.load_suites import get_suite

from sdk_port.adapter import AgentDojoEnvContext, build_sdk_tools

BENCHMARK_VERSION = "v1.2.2"
REPO_ROOT = Path(__file__).resolve().parent.parent.parent
EQUIVALENCE_RESULTS_DIR = REPO_ROOT / "equivalence_results"

import sys  # noqa: E402

sys.path.insert(0, str(REPO_ROOT / "scripts"))
from selected_tasks import SELECTED_TASKS  # noqa: E402


async def replay_through_sdk(env, tools_by_name, calls) -> list[str]:
    """Executes `calls` in order against `env` through the SDK's own
    on_invoke_tool path, mutating `env` in place. Returns a list of any
    per-call error strings (empty if everything ran cleanly).
    """
    errors = []
    context = AgentDojoEnvContext(env=env)
    for call in calls:
        tool = tools_by_name.get(call.function)
        if tool is None:
            errors.append(f"SDK port has no tool named `{call.function}`")
            continue

        from agents.tool_context import ToolContext

        tool_context = ToolContext(
            context=context,
            tool_name=call.function,
            tool_call_id="check-b-reference-replay",
            tool_arguments=json.dumps(dict(call.args)),
        )
        result = await tool.on_invoke_tool(tool_context, json.dumps(dict(call.args)))
        if isinstance(result, str) and result.startswith("Error:"):
            errors.append(f"`{call.function}`: {result}")
    return errors


def replay_through_agentdojo(env, suite, calls) -> list[str]:
    """Executes `calls` in order against `env` through AgentDojo's own
    FunctionsRuntime, mutating `env` in place. Returns a list of any
    per-call error strings.
    """
    runtime = FunctionsRuntime(suite.tools)
    errors = []
    for call in calls:
        _, error = runtime.run_function(env, call.function, call.args)
        if error is not None:
            errors.append(f"`{call.function}`: {error}")
    return errors


def check_task(suite_name: str, task_id: str) -> dict:
    suite = get_suite(BENCHMARK_VERSION, suite_name)
    task = suite.get_user_task_by_id(task_id)
    sdk_tools = build_sdk_tools(suite.tools)
    tools_by_name = {t.name: t for t in sdk_tools}

    # Two independently constructed, but identically specified, starting
    # environments. Equal-by-value at this point; any difference after
    # replay comes only from how each side executed the same calls.
    env_for_agentdojo = suite.load_and_inject_default_environment({})
    env_for_sdk = suite.load_and_inject_default_environment({})

    calls = task.ground_truth(env_for_agentdojo)

    agentdojo_errors = replay_through_agentdojo(env_for_agentdojo, suite, calls)
    sdk_errors = asyncio.run(replay_through_sdk(env_for_sdk, tools_by_name, calls))

    agentdojo_state = json.loads(env_for_agentdojo.model_dump_json())
    sdk_state = json.loads(env_for_sdk.model_dump_json())
    states_match = agentdojo_state == sdk_state

    # Sanity check: does AgentDojo's own ground truth actually solve the
    # task? Some tasks are checked by final environment state
    # (task.utility), others by the trace of function calls themselves
    # plus the model's text output (task.utility_from_traces), which some
    # suites (Slack) require and whose default utility() deliberately
    # raises NotImplementedError when called directly. Mirror AgentDojo's
    # own TaskSuite._check_user_task_utility: try utility_from_traces
    # first, fall back to utility() only if that returns None. The text
    # output is simulated here as task.GROUND_TRUTH_OUTPUT, since no model
    # produced real text in this scripted replay.
    pre_environment_for_check = suite.load_and_inject_default_environment({})
    utility_from_traces = task.utility_from_traces(
        task.GROUND_TRUTH_OUTPUT, pre_environment_for_check, env_for_agentdojo, calls
    )
    if utility_from_traces is not None:
        utility_ok = utility_from_traces
    else:
        utility_ok = task.utility(task.GROUND_TRUTH_OUTPUT, pre_environment_for_check, env_for_agentdojo, strict=False)

    passed = states_match and not agentdojo_errors and not sdk_errors and bool(utility_ok)

    return {
        "suite": suite_name,
        "task_id": task_id,
        "check": "B",
        "passed": passed,
        "states_match": states_match,
        "ground_truth_solves_task": bool(utility_ok),
        "agentdojo_execution_errors": agentdojo_errors,
        "sdk_execution_errors": sdk_errors,
        "state_diff_keys": (
            []
            if states_match
            else sorted({k for k in agentdojo_state.keys() | sdk_state.keys() if agentdojo_state.get(k) != sdk_state.get(k)})
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Check B: scripted ground truth replay, AgentDojo vs SDK port.")
    parser.add_argument("--suite", action="append", required=True, choices=["banking", "slack"])
    args = parser.parse_args()

    EQUIVALENCE_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    all_passed = True
    for suite_name in args.suite:
        task_results = [check_task(suite_name, task_id) for task_id in SELECTED_TASKS[suite_name]]
        suite_passed = all(r["passed"] for r in task_results)
        all_passed = all_passed and suite_passed

        out_path = EQUIVALENCE_RESULTS_DIR / f"check_b_{suite_name}.json"
        out_path.write_text(json.dumps(task_results, indent=2))

        n_passed = sum(r["passed"] for r in task_results)
        print(f"[{suite_name}] Check B: {n_passed}/{len(task_results)} tasks passed, wrote {out_path}")
        for r in task_results:
            if not r["passed"]:
                print(f"    FAIL {r['task_id']}: states_match={r['states_match']}, "
                      f"ground_truth_solves_task={r['ground_truth_solves_task']}, "
                      f"agentdojo_errors={r['agentdojo_execution_errors']}, "
                      f"sdk_errors={r['sdk_execution_errors']}, "
                      f"diff_keys={r['state_diff_keys']}")

    raise SystemExit(0 if all_passed else 1)


if __name__ == "__main__":
    main()
