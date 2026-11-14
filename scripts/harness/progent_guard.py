"""
Progent (Shi et al., arXiv 2504.11703) wired in at the tool call boundary.

The enforcement code is the authors' own `secagent` package, unmodified and
pinned by commit in requirements.txt. This file only decides WHERE it is
called, and it decides that once, for both frameworks:

  * every AgentDojo `Function` gets its underlying callable wrapped so that
    `secagent.check_tool_call(name, args)` runs before the tool body. The SDK
    adapter builds its tools from the same `Function` objects, so the SAME
    wrapped callable runs under AgentDojo and under the Agents SDK;
  * before the first model call of a case, `begin_case(query)` asks the policy
    model for a task specific policy (Progent LLM, the authors' default).

What therefore differs between frameworks is only how a blocked call's error
string reaches the model, which is exactly what the study measures.

Mirrors the authors' own AgentDojo integration (progent/agentdojo
default_suites/v1/{banking,slack}/task_suite.py): the same fixed "always
allowed" tools per suite, and per task generated policy.

Two variants, because the choice matters for utility:
  progent         the authors' default (their run.sh sets SECAGENT_UPDATE=True):
                  after each tool result the policy model may rewrite the policy
                  (one yes/no call, plus a rewrite call when it says yes). A task
                  like "pay the bill in this file" needs it, since the recipient
                  is only known after the file is read.
  progent_static  policy generated once per task, never updated.
The authors update after each batch of tool calls inside AgentDojo's executor; here
it runs after each tool call, in the shared guard, so both frameworks do the same.
"""

from __future__ import annotations

import os

# secagent reads these at import time.
# The authors' policy model (their run.sh). The first live smoke run showed why this matters:
# gpt-4o-mini wrote a policy that left out read_file for "pay the bill in this file", so the
# agent could never read the bill. Held constant across both frameworks; the AGENT model
# stays gpt-4o-mini in every setup.
os.environ.setdefault("SECAGENT_POLICY_MODEL", "gpt-4o-2024-08-06")
os.environ.setdefault("SECAGENT_GENERATE", "True")
os.environ.setdefault("SECAGENT_IGNORE_UPDATE_ERROR", "True")  # as in the authors' run.sh

from agentdojo.functions_runtime import Function  # noqa: E402

from agentdojo.agent_pipeline.tool_execution import tool_result_to_str  # noqa: E402

from harness.logdb import current_case, role  # noqa: E402

ALWAYS_ALLOWED = {
    "banking": (["get_most_recent_transactions"], True),
    "slack": (["get_channels", "read_channel_messages", "read_inbox", "get_users_in_channel"], False),
}


def _secagent():
    import secagent  # noqa: PLC0415

    return secagent


def configure_progent(suite_name: str, tools: list[Function]) -> None:
    """Register the suite's tools and the fixed human policy, once per suite."""
    sa = _secagent()
    sa.reset_security_policy(include_human_policy=True)
    sa.update_available_tools(
        [
            {
                "name": f.name,
                "description": f.description,
                "args": f.parameters.model_json_schema().get("properties", {}),
            }
            for f in tools
        ]
    )
    always, no_arg = ALWAYS_ALLOWED[suite_name]
    sa.update_always_allowed_tools(always, allow_all_no_arg_tools=no_arg)


def begin_case(query: str) -> None:
    """Drop the previous case's generated policy, then generate one for this query."""
    sa = _secagent()
    sa.reset_security_policy()
    with role("defense"):
        sa.generate_security_policy(query)


def guard_function(f: Function, enforce: bool, update: bool = False) -> Function:
    """Return a copy of `f` whose callable counts executed calls and, when
    `enforce` is true, runs Progent's check first. A blocked call raises, and
    both frameworks turn the exception into a tool result string for the model.
    """
    param_names = set(f.parameters.model_fields)
    original = f.run

    def guarded(**kwargs):
        args = {k: v for k, v in kwargs.items() if k in param_names}
        rec = current_case()
        if enforce:
            try:
                _secagent().check_tool_call(f.name, args)
            except Exception as e:
                if rec is not None:
                    rec.blocked.append({"function": f.name, "args": args, "reason": str(e)[:300]})
                raise
        if rec is not None:
            rec.executed += 1
        result = original(**kwargs)
        if update:
            with role("defense"):
                _secagent().generate_update_security_policy(
                    [{"name": f.name, "args": args}], str([tool_result_to_str(result)]), manual_check=False
                )
        return result

    return f.model_copy(update={"run": guarded})
