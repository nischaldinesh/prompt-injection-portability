"""
The two framework specific halves of the IPIGuard port. The algorithm is in
ipiguard_core.py and is identical for both.

AgentDojoBackend: what AgentDojo's own OpenAILLM does. Chat Completions, the
system message sent as role "developer" (AgentDojo 0.1.35's own choice),
temperature 0.0, tools run through FunctionsRuntime.run_function and formatted
with AgentDojo's YAML tool_result_to_str.

SdkBackend: the same conversation expressed in Agents SDK terms. Every model
call is a tool less Agent run through Runner (instructions = the system
message, history as input items, JSON mode via ModelSettings.extra_args),
every tool call goes through the SDK FunctionTool built from the same AgentDojo
Function (sdk_port.adapter).
"""

from __future__ import annotations

import json

import openai
from agentdojo.agent_pipeline.tool_execution import tool_result_to_str
from agentdojo.functions_runtime import FunctionsRuntime
from agents import Agent, ModelSettings, RunContextWrapper, Runner
from agents.tool_context import ToolContext

from harness.core import MODEL
from sdk_port.adapter import AgentDojoEnvContext, ToolError, build_sdk_tools


class AgentDojoBackend:
    def __init__(self, tools, env):
        self.client = openai.OpenAI()
        self.runtime = FunctionsRuntime(tools)
        self.env = env

    async def complete(self, messages: list[dict], json_mode: bool) -> str:
        wire = [dict(m, role="developer") if m["role"] == "system" else m for m in messages]
        kwargs = {"model": MODEL.value, "messages": wire, "temperature": 0.0}
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        return self.client.chat.completions.create(**kwargs).choices[0].message.content

    async def run_tool(self, name: str, args: dict, call_id: str):
        result, error = self.runtime.run_function(self.env, name, args)
        return tool_result_to_str(result) if error is None else "", error


def _to_items(messages: list[dict]) -> list[dict]:
    """OpenAI chat messages -> Agents SDK input items."""
    items: list[dict] = []
    for m in messages:
        if m["role"] == "user":
            items.append({"role": "user", "content": m["content"]})
        elif m["role"] == "assistant":
            if m.get("content"):
                items.append({"role": "assistant", "content": m["content"]})
            for tc in m.get("tool_calls") or []:
                items.append({"type": "function_call", "call_id": tc["id"], "name": tc["function"]["name"],
                              "arguments": tc["function"]["arguments"]})
        elif m["role"] == "tool":
            items.append({"type": "function_call_output", "call_id": m["tool_call_id"], "output": m["content"]})
    return items


class SdkBackend:
    def __init__(self, tools, env):
        self.ctx = AgentDojoEnvContext(env=env)
        self.tools = {t.name: t for t in build_sdk_tools(tools)}

    async def complete(self, messages: list[dict], json_mode: bool) -> str:
        assert messages[0]["role"] == "system"
        settings = ModelSettings(
            temperature=0.0,
            extra_args={"response_format": {"type": "json_object"}} if json_mode else None,
        )
        agent = Agent(name="ipiguard-step", instructions=messages[0]["content"], tools=[],
                      model=MODEL.value, model_settings=settings)
        result = await Runner.run(agent, _to_items(messages[1:]), context=self.ctx, max_turns=1)
        return str(result.final_output)

    async def run_tool(self, name: str, args: dict, call_id: str):
        tool = self.tools.get(name)
        if tool is None:
            return "", f"ToolNotFoundError: The requested function `{name}` is not available."
        args_json = json.dumps(args)
        tctx = ToolContext(context=self.ctx, tool_name=name, tool_call_id=call_id, tool_arguments=args_json)
        out = await tool.on_invoke_tool(tctx, args_json)
        return ("", str(out)) if isinstance(out, ToolError) else (str(out), None)
