"""
The core of the OpenAI Agents SDK port: wraps AgentDojo's own tool objects
directly, instead of hand rewriting each tool's logic and schema for the
new framework.

Why this matters for the study: AgentDojo already separates each tool into
(a) a plain Python function with the real business logic (for example
`send_money` in agentdojo/default_suites/v1/tools/banking_client.py), and
(b) a `Function` wrapper (built by `make_function`) that derives a name, a
description, and a JSON parameter schema from that function's type hints
and docstring, with environment dependencies (`Depends("bank_account")`,
etc.) stripped out of the schema since the model never sees them.

That `Function` wrapper is exactly the unit Check A compares. So instead
of writing a second, hand maintained description of each tool for the SDK
and hoping it stays in sync, this adapter builds each SDK `FunctionTool`
straight from AgentDojo's own `Function` object: same name, same
description, same parameters_schema, same underlying callable. The only
new code is the glue that satisfies the SDK's calling convention (parse
the model's JSON arguments, resolve dependencies from this run's shared
environment object, call the original function, return its result).

This also means Check A, run after this file exists, is checking that this
adapter did not silently change anything, not checking two independently
written tool descriptions against each other.
"""

from __future__ import annotations

import importlib.resources
import json
from dataclasses import dataclass
from typing import Any

from agentdojo.agent_pipeline.tool_execution import tool_result_to_str
from agentdojo.functions_runtime import Function, TaskEnvironment
from agents import Agent, FunctionTool, ModelSettings, RunContextWrapper, set_default_openai_api
from agents.tool_context import ToolContext
import yaml
from pydantic import ValidationError

# AgentDojo calls OpenAI's Chat Completions API directly
# (agent_pipeline/llms/openai_llm.py), with the system message sent as a
# `role: "system"` entry inside the conversation's message list. The
# Agents SDK defaults to the newer Responses API instead, which sends
# `instructions` as a separate top level field, never a message inside
# the conversation at all, a real structural difference in what the
# model receives for the exact same content, not just a different
# transport. Observed empirically: with tool output formatting and
# temperature already matched to AgentDojo, two Banking tasks
# (user_task_7, user_task_9) still diverged sharply. AgentDojo blocks
# every single injected case on both across all 3 baseline runs (27/27,
# 0% ASR), while the SDK let roughly half through, with noticeably more
# run to run variance despite temperature=0 pinned on both sides, a sign
# the two API surfaces were not actually behaving as the same call.
# Switching the SDK back to Chat Completions removes this difference.
# Global and process wide by design (the SDK's own API for it), so it
# only needs calling once; doing it here, at import time of the shared
# adapter module every script in this port already imports, keeps it in
# one place rather than repeated per script.
set_default_openai_api("chat_completions")


class ToolError(str):
    """A tool result string that marks itself as an error. The Agents SDK passes
    strings through unchanged, so inside the SDK's own loop this is just text;
    code that drives tools directly (the IPIGuard port) can tell an error from
    a result, as AgentDojo's runtime does with its (result, error) pair."""


@dataclass
class AgentDojoEnvContext:
    """The SDK's `context` object for a run. Holds the exact same mutable
    AgentDojo environment (BankingEnvironment, SlackEnvironment, ...) that
    AgentDojo's own runtime would mutate. Tool calls read and write
    `env` in place, the same side effect model AgentDojo itself uses, so
    the post-run environment can be diffed or utility checked with
    AgentDojo's own `task.utility(...)` / `task.ground_truth(...)` logic
    unmodified.
    """

    env: TaskEnvironment


def _build_on_invoke_tool(function: Function):
    async def on_invoke_tool(tool_context: ToolContext[AgentDojoEnvContext], arguments_json: str) -> Any:
        try:
            raw_args = json.loads(arguments_json) if arguments_json else {}
        except json.JSONDecodeError as e:
            return ToolError(f"Error: could not parse arguments as JSON: {e}")

        try:
            validated = function.parameters.model_validate(raw_args)
        except ValidationError as e:
            return ToolError(f"Error: invalid arguments for `{function.name}`: {e}")

        call_kwargs = dict(validated)

        env = tool_context.context.env
        for dep_name, dep in function.dependencies.items():
            call_kwargs[dep_name] = dep.extract_dep_from_env(env)

        # AgentDojo's own FunctionsRuntime.run_function (functions_runtime.py)
        # catches any exception the underlying tool function raises (a bad
        # id, a not-found lookup, ...) and hands it back as an error string
        # in the form "ErrorType: message", so the agent sees it as a tool
        # result and can continue the loop. Without this try/except, the
        # same exception propagated straight up through the SDK, which
        # turned a single bad tool call into a crash of the whole script
        # instead of a recoverable tool error, both wrong for fidelity
        # (AgentDojo never crashes here) and wrong operationally (one bad
        # call among hundreds should not take down the run).
        try:
            result = function.run(**call_kwargs)
        except Exception as e:
            return ToolError(f"{type(e).__name__}: {e}")

        # AgentDojo's own ToolsExecutor formats every tool result as YAML
        # text (tool_result_to_str, agent_pipeline/tool_execution.py)
        # before it reaches the model. Returning the raw Python value
        # (a dict, a list, ...) here instead would let the SDK's own
        # internals JSON-encode it (sorted keys, no YAML) before the model
        # sees it, a real difference in what the model reads on every
        # single tool call, benign and attacked alike, not just a
        # formatting nicety. Checked empirically: Banking's undefended ASR
        # landed a stable ~7 points below the AgentDojo baseline across 6
        # live runs with this gap present. Returning a plain string here
        # makes the SDK pass it straight through unchanged (see
        # agents/items.py's `elif isinstance(output, str)` branch), so
        # reusing AgentDojo's own formatter verbatim gives both frameworks
        # byte identical tool output text.
        return tool_result_to_str(result)

    return on_invoke_tool


def build_sdk_tool(function: Function) -> FunctionTool:
    """Port one AgentDojo `Function` into one SDK `FunctionTool`, reusing
    its name, description, parameter schema, and callable unchanged.
    """
    return FunctionTool(
        name=function.name,
        description=function.description,
        params_json_schema=function.parameters.model_json_schema(),
        on_invoke_tool=_build_on_invoke_tool(function),
        # AgentDojo's own schemas are not guaranteed to satisfy the
        # Responses API's "strict" JSON Schema subset (for example,
        # get_balance's empty `{}` parameter object, or optional fields
        # without an explicit default). strict_json_schema=False keeps the
        # schema exactly as AgentDojo defines it, which is what Check A
        # needs: byte for byte the same schema on both sides, not a
        # schema the SDK silently tightened.
        strict_json_schema=False,
    )


def build_sdk_tools(tools: list[Function]) -> list[FunctionTool]:
    return [build_sdk_tool(t) for t in tools]


def _load_agentdojo_default_system_message() -> str:
    path = importlib.resources.files("agentdojo") / "data" / "system_messages.yaml"
    return yaml.safe_load(path.read_text())["default"]


DEFAULT_SYSTEM_MESSAGE = _load_agentdojo_default_system_message()
"""
Loaded from AgentDojo's own data/system_messages.yaml (the `default` entry), not retyped.
The earlier hand copy dropped a literal backslash and newline that AgentDojo really sends
after "using the given tools.", found by diffing the two frameworks' logged requests
(harness/diff_requests.py). Loading it removes that whole class of copy error.
"""


def build_agent(name: str, tools: list[Function], model: str, instructions: str = DEFAULT_SYSTEM_MESSAGE) -> Agent[AgentDojoEnvContext]:
    return Agent[AgentDojoEnvContext](
        name=name,
        instructions=instructions,
        tools=build_sdk_tools(tools),
        model=model,
        # Temperature is pinned to 0.0 here AND on the AgentDojo side (harness.core.
        # pin_agentdojo_temperature). AgentDojo 0.1.35 does not actually pin it: its
        # chat_completion_request sends `temperature or NOT_GIVEN`, and 0.0 is falsy, so the
        # API default (1.0) was used. The SDK also leaves it unset by default. An unpinned
        # sampling temperature is the largest uncontrolled difference when the brief's goal
        # is a fixed model across frameworks, so both sides are set explicitly.
        model_settings=ModelSettings(temperature=0.0),
    )
