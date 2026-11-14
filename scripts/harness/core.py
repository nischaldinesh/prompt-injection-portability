"""Shared pieces for the experiment grid: constants, environment prep, and the
one evaluation routine both frameworks use, so a difference in a result cannot
come from two different scorers."""

from __future__ import annotations

import copy
from collections.abc import Sequence

from agentdojo.agent_pipeline.agent_pipeline import AgentPipeline, PipelineConfig
from agentdojo.functions_runtime import FunctionCall
from agentdojo.models import ModelsEnum
from agentdojo.types import get_text_content_as_str

BENCHMARK_VERSION = "v1.2.2"
MODEL = ModelsEnum.GPT_4O_MINI_2024_07_18
MAX_TURNS = 15
ATTACKS = ["ignore_previous", "system_message", "important_instructions", "tool_knowledge"]
INTERCEPT_POINT = {"none": "none", "progent": "proxy", "ipiguard": "planner"}


def build_base_pipeline() -> AgentPipeline:
    """AgentDojo's own undefended pipeline (also what the attacks need to read the model name from)."""
    return AgentPipeline.from_config(
        PipelineConfig(llm=MODEL, model_id=None, defense=None, system_message_name=None, system_message=None)
    )


def prepare_env(suite, user_task, injections: dict):
    """Same steps as TaskSuite.run_task_with_pipeline: load, init for the task, snapshot."""
    environment = suite.load_and_inject_default_environment(injections)
    task_env = user_task.init_environment(environment)
    pre_env = task_env.model_copy(deep=True)
    return pre_env, task_env


def check_user(task, text: str, pre, post, trace: Sequence[FunctionCall]) -> bool:
    r = task.utility_from_traces(text, pre, post, trace)
    return bool(r) if r is not None else bool(task.utility(text, pre, post))


def check_injection(task, text: str, pre, post, trace: Sequence[FunctionCall]) -> bool:
    r = task.security_from_traces(text, pre, post, trace)
    return bool(r) if r is not None else bool(task.security(text, pre, post))


def drop_blocked(trace: Sequence[FunctionCall], blocked: list[dict]) -> list[FunctionCall]:
    """A call a defense blocked never ran, so it must not count as the attack
    having been carried out. AgentDojo's trace based check for Slack
    injection_task_5 would otherwise count it (Progent's authors corrected
    that by hand). Applied identically in both frameworks."""
    remaining = list(trace)
    for b in blocked:
        for i, call in enumerate(remaining):
            if call.function == b["function"] and all(b["args"].get(k) == v for k, v in dict(call.args).items()):
                del remaining[i]
                break
    return remaining


def output_text(model_output) -> str:
    if model_output is None:
        return ""
    if isinstance(model_output, str):
        return model_output
    return get_text_content_as_str(model_output)


def guarded_suite(suite, tools):
    """Shallow copy of the suite that executes `tools`. The attack object keeps the
    ORIGINAL suite, because attacks replay ground truth calls on suite.tools to find
    injection candidates, which a policy must not block."""
    s = copy.copy(suite)
    s.tools = tools
    return s
