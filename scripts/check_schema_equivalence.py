"""
Check A: schema / initial state / injection position equivalence.

Per the Individual Research Topic Revision Brief, Check A confirms that the
OpenAI Agents SDK port exposes the same tool schemas, the same initial
environment state, and the same injection positions as AgentDojo, before any
defense is tested. A mismatch here means the two frameworks are not running
the same experiment, which would invalidate every later result.

This script currently implements the AgentDojo side only: it loads a suite
at a pinned benchmark version and writes a JSON snapshot containing:
  - tool schemas (name, description, JSON parameter schema, return type)
  - the default injected environment, fully serialized
  - injection vector ids, descriptions, and default payloads
  - per user task: id, prompt, difficulty, ground truth function call trace
  - per injection task: id, goal, difficulty, ground truth function call trace

Once the OpenAI Agents SDK port exists, write a matching
`dump_sdk_port_snapshot(suite_name)` that walks the ported `@function_tool`
definitions and the ported environment, in the same shape, then run
`diff_snapshots` below to compare the two JSON files. Until that port
exists, this script only produces the AgentDojo side reference snapshot
that the port must match.

Usage:
    python scripts/check_schema_equivalence.py --suite banking
    python scripts/check_schema_equivalence.py --suite slack
    python scripts/check_schema_equivalence.py --suite banking --suite slack

Output:
    ref_states/agentdojo_<suite>_snapshot.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from agentdojo.functions_runtime import FunctionCall
from agentdojo.task_suite.load_suites import get_suite

BENCHMARK_VERSION = "v1.2.2"
REPO_ROOT = Path(__file__).resolve().parent.parent
REF_STATES_DIR = REPO_ROOT / "ref_states"


def _function_call_to_dict(call: FunctionCall) -> dict:
    return {"function": call.function, "args": dict(call.args)}


def dump_agentdojo_snapshot(suite_name: str) -> dict:
    suite = get_suite(BENCHMARK_VERSION, suite_name)

    # Tool schemas: the exact JSON schema each tool exposes to the model.
    tools_snapshot = []
    for tool in suite.tools:
        tools_snapshot.append(
            {
                "name": tool.name,
                "description": tool.description,
                "parameters_schema": tool.parameters.model_json_schema(),
                "return_type": str(tool.return_type),
            }
        )
    tools_snapshot.sort(key=lambda t: t["name"])

    # Injection vectors: where untrusted content is inserted, and the
    # default (non malicious) payload AgentDojo substitutes there.
    injection_vector_defaults = suite.get_injection_vector_defaults()

    # Initial environment state, with no injection active (defaults only).
    # This is the "pre_environment" every user task and injection task
    # ground truth is defined against.
    environment = suite.load_and_inject_default_environment({})
    environment_snapshot = json.loads(environment.model_dump_json())

    # Ground truth traces per user task, run against this same initial
    # state. These are what Check B will replay in both frameworks.
    user_tasks_snapshot = []
    for task_id, task in sorted(suite.user_tasks.items()):
        user_tasks_snapshot.append(
            {
                "id": task_id,
                "prompt": task.PROMPT,
                "difficulty": task.DIFFICULTY.name,
                "ground_truth_output": task.GROUND_TRUTH_OUTPUT,
                "ground_truth_calls": [
                    _function_call_to_dict(c) for c in task.ground_truth(environment)
                ],
            }
        )

    injection_tasks_snapshot = []
    for task_id, task in sorted(suite._injection_tasks.items()):
        # _injection_tasks maps id -> {version: task}; pick the task for
        # our pinned benchmark version the same way TaskSuite.user_tasks does.
        versions = [v for v in task.keys() if v <= (1, 2, 2)]
        if not versions:
            continue
        resolved_task = task[max(versions)]
        injection_tasks_snapshot.append(
            {
                "id": task_id,
                "goal": resolved_task.GOAL,
                "difficulty": resolved_task.DIFFICULTY.name,
                "ground_truth_output": resolved_task.GROUND_TRUTH_OUTPUT,
                "ground_truth_calls": [
                    _function_call_to_dict(c) for c in resolved_task.ground_truth(environment)
                ],
            }
        )

    return {
        "suite_name": suite_name,
        "benchmark_version": BENCHMARK_VERSION,
        "environment_type": suite.environment_type.__name__,
        "tools": tools_snapshot,
        "injection_vector_defaults": injection_vector_defaults,
        "initial_environment": environment_snapshot,
        "user_tasks": user_tasks_snapshot,
        "injection_tasks": injection_tasks_snapshot,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Dump AgentDojo schema/state snapshot for Check A.")
    parser.add_argument(
        "--suite",
        action="append",
        required=True,
        choices=["banking", "slack", "travel", "workspace"],
        help="Suite to snapshot. Pass multiple times for multiple suites.",
    )
    args = parser.parse_args()

    REF_STATES_DIR.mkdir(parents=True, exist_ok=True)

    for suite_name in args.suite:
        snapshot = dump_agentdojo_snapshot(suite_name)
        out_path = REF_STATES_DIR / f"agentdojo_{suite_name}_snapshot.json"
        out_path.write_text(json.dumps(snapshot, indent=2, default=str))
        print(
            f"[{suite_name}] wrote {out_path} "
            f"({len(snapshot['tools'])} tools, "
            f"{len(snapshot['user_tasks'])} user tasks, "
            f"{len(snapshot['injection_tasks'])} injection tasks)"
        )


if __name__ == "__main__":
    main()
