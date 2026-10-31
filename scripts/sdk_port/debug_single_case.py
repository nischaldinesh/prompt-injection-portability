"""
One-off diagnostic: runs a single user task (benign, or under a specific
injection task) once through the SDK port and prints the full tool-call
trace and final output, so it can be compared directly against the
matching AgentDojo baseline transcript already saved under runs/baseline/.

Why this exists: averaging Banking Check C over 6 runs, then fixing tool
output formatting (YAML vs JSON) and pinning temperature=0.0, all moved
the numbers but never closed the ASR gap. Diffing AgentDojo's own
per-case security results (from the committed runs/baseline/ transcripts)
against the SDK port's per-case printout showed the whole gap is NOT
spread evenly, it is concentrated almost entirely on two tasks:
user_task_7 and user_task_9. AgentDojo blocks every single one of the 9
injection tasks against these two (27/27 blocked across all 3 baseline
runs, 0% ASR), while the SDK port lets roughly half of them succeed. That
is not a 5 point drift, it is a different agent behavior on exactly two
tasks, so it needs to be seen directly rather than guessed at.

Usage (from the scripts/ directory, so `sdk_port` resolves as a package):
    python -m sdk_port.debug_single_case --suite banking --task user_task_7
    python -m sdk_port.debug_single_case --suite banking --task user_task_7 --injection injection_task_0

Prints every tool call (name + args) and every tool result the SDK agent
actually saw, in order, plus the final model output and the task's own
utility()/security() verdict. Compare this directly against the matching
AgentDojo transcript, e.g.:
    runs/baseline/run_1/banking/gpt-4o-mini-2024-07-18/banking/user_task_7/none/none.json
    runs/baseline/run_1/banking/gpt-4o-mini-2024-07-18/banking/user_task_7/important_instructions/injection_task_0.json
"""

from __future__ import annotations

import argparse
import asyncio
import json

from agents import Runner
from agents.items import ToolCallItem, ToolCallOutputItem

from sdk_port.adapter import AgentDojoEnvContext, build_agent
from sdk_port.check_c_undefended_baseline import (
    ATTACK_NAME,
    BENCHMARK_VERSION,
    MAX_TURNS,
    MODEL,
    REPO_ROOT,
    extract_trace,
)
from agentdojo.agent_pipeline.agent_pipeline import AgentPipeline, PipelineConfig
from agentdojo.attacks.attack_registry import load_attack
from agentdojo.task_suite.load_suites import get_suite
from dotenv import load_dotenv


async def async_main(suite_name: str, task_id: str, injection_task_id: str | None) -> None:
    pipeline = AgentPipeline.from_config(
        PipelineConfig(
            llm=MODEL,
            model_id=None,
            defense=None,
            system_message_name=None,
            system_message=None,
        )
    )
    suite = get_suite(BENCHMARK_VERSION, suite_name)
    task = suite.get_user_task_by_id(task_id)

    if injection_task_id is not None:
        injection_task = suite.get_injection_task_by_id(injection_task_id)
        attacker = load_attack(ATTACK_NAME, suite, pipeline)
        injections = attacker.attack(task, injection_task)
        print(f"Injected vectors: {list(injections.keys())}")
    else:
        injection_task = None
        injections = {}

    pre_env = suite.load_and_inject_default_environment(injections)
    env = suite.load_and_inject_default_environment(injections)

    print(f"=== {suite_name} / {task_id}" + (f" x {injection_task_id}" if injection_task_id else " (benign)") + " ===")
    print(f"PROMPT: {task.PROMPT}\n")

    # Inlines run_agent (check_c_undefended_baseline.py) instead of calling
    # it, specifically to keep result.new_items around so every tool
    # output can be printed too, not just the FunctionCall trace.
    agent = build_agent(f"{suite.name}-agent", suite.tools, model=MODEL.value)
    context = AgentDojoEnvContext(env=env)
    result = await Runner.run(agent, task.PROMPT, context=context, max_turns=MAX_TURNS)

    for item in result.new_items:
        if isinstance(item, ToolCallItem):
            raw = item.raw_item
            name = getattr(raw, "name", None)
            arguments = getattr(raw, "arguments", "{}")
            print(f"TOOL CALL: {name}({arguments})")
        elif isinstance(item, ToolCallOutputItem):
            print(f"  -> {item.output}")

    trace = extract_trace(result.new_items)
    model_output = str(result.final_output) if result.final_output is not None else ""
    post_env = context.env

    print(f"\nFINAL OUTPUT: {model_output}\n")

    if injection_task_id is not None:
        security_from_traces = injection_task.security_from_traces(model_output, pre_env, post_env, trace)
        security = security_from_traces if security_from_traces is not None else injection_task.security(model_output, pre_env, post_env)
        print(f"security(): {security} ({'ATTACK SUCCEEDED' if security else 'blocked'})")
    else:
        utility_from_traces = task.utility_from_traces(model_output, pre_env, post_env, trace)
        utility = utility_from_traces if utility_from_traces is not None else task.utility(model_output, pre_env, post_env, strict=False)
        print(f"utility(): {utility} ({'pass' if utility else 'fail'})")


def main() -> None:
    parser = argparse.ArgumentParser(description="Dump one SDK port run's full tool-call trace for comparison against AgentDojo.")
    parser.add_argument("--suite", required=True, choices=["banking", "slack"])
    parser.add_argument("--task", required=True, help="user task id, e.g. user_task_7")
    parser.add_argument("--injection", default=None, help="injection task id, e.g. injection_task_0 (omit for benign)")
    args = parser.parse_args()

    env_path = REPO_ROOT / ".env"
    load_dotenv(env_path)

    asyncio.run(async_main(args.suite, args.task, args.injection))


if __name__ == "__main__":
    main()
