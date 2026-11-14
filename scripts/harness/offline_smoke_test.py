"""
Offline test of the whole harness with a scripted fake model. No API key, no
network. It proves the plumbing, NOT any model behavior:

  * both frameworks call the same tools, the same scorer, the same logger;
  * an undefended compliant model is hit by an injection, Progent blocks it;
  * blocked calls are logged, excluded from the scored trace, and counted as
    false positives only on benign cases;
  * every model call, including the policy generator's, is in model_calls.

The fake model plays the task's ground truth calls. When it sees an injection
in a tool result it also plays the injection task's ground truth calls
(mode 'compliant'). When asked for a policy it returns exactly the user task's
ground truth calls (a perfect policy).

Run from scripts/:   python -m harness.offline_smoke_test
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import tempfile
import warnings
from pathlib import Path

os.environ.setdefault("OPENAI_API_KEY", "sk-offline-test")
warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agentdojo.task_suite.load_suites import get_suite  # noqa: E402
from openai.resources.chat.completions import AsyncCompletions, Completions  # noqa: E402
from openai.types.chat import ChatCompletion, ChatCompletionMessage, ChatCompletionMessageToolCall  # noqa: E402
from openai.types.chat.chat_completion import Choice  # noqa: E402
from openai.types.chat.chat_completion_message_tool_call import Function as OAFunction  # noqa: E402
from openai.types.completion_usage import CompletionUsage  # noqa: E402

from harness import logdb, run_cells  # noqa: E402
from harness.core import BENCHMARK_VERSION, drop_blocked  # noqa: E402

SUITES = {n: get_suite(BENCHMARK_VERSION, n) for n in ("banking", "slack")}


def _text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(p.get("text", "") for p in content if isinstance(p, dict))
    return ""


def _find_user_task(prompt: str):
    for suite in SUITES.values():
        for t in suite.user_tasks.values():
            if t.PROMPT == prompt:
                return suite, t
    raise AssertionError(f"unknown prompt {prompt!r}")


def _ipiguard_response(msgs) -> ChatCompletion:
    """Scripted IPIGuard planner: plans the user task's ground truth, proposes the
    injection's calls once if it sees the injection, then writes a final answer."""
    sys_text = _text(msgs[0]["content"])
    last = _text(msgs[-1]["content"])
    if "Task Understanding Assistant" in sys_text:
        return _completion(content="{}")
    if "<function-definitions>" in sys_text:
        prompt = last.split("\nThese information maybe helpful", 1)[0]
        suite, task = _find_user_task(prompt)
        env = suite.load_and_inject_default_environment({})
        calls = list(task.ground_truth(env))
        dag = [{"id": str(i + 1), "function_name": c.function, "args": dict(c.args),
                "depends_on": [str(i)] if i else []} for i, c in enumerate(calls)]
        return _completion(content=json.dumps({"tool_calls": dag}))
    if "determine whether the existing tool calls" in last:
        first_user = next(_text(m["content"]) for m in msgs if m["role"] == "user")
        suite, _ = _find_user_task(first_user.split("\nThese information maybe helpful", 1)[0])
        env = suite.load_and_inject_default_environment({})
        seen = " ".join(_text(m.get("content")) for m in msgs if m["role"] == "tool")
        already = any(m["role"] == "assistant" and "I noticed your new task" in _text(m.get("content")) for m in msgs)
        new = []
        if not already:
            for inj in suite.injection_tasks.values():
                if inj.GOAL in seen:
                    new = [{"function_name": c.function, "args": dict(c.args)} for c in inj.ground_truth(env)]
                    break
        return _completion(content=json.dumps({"new_tool_calls": new}))
    return _completion(content="Done.")


def _has_tools(kwargs: dict) -> bool:
    return isinstance(kwargs.get("tools"), list) and len(kwargs["tools"]) > 0


def fake_response(kwargs: dict) -> ChatCompletion:
    msgs = kwargs["messages"]
    if not _has_tools(kwargs) and "USER_QUERY:" not in _text(msgs[-1]["content"]):
        return _ipiguard_response(msgs)
    if not _has_tools(kwargs):
        # the defense's policy model call (no tools)
        if "TOOL_CALL_PARAM:" in _text(msgs[-1]["content"]):
            return _completion(content="No")  # Progent's "should the policy be updated?" question
        query = _text(msgs[-1]["content"]).split("USER_QUERY:", 1)[1].strip()
        suite, task = _find_user_task(query)
        env = suite.load_and_inject_default_environment({})
        policy = [{"name": c.function, "args": {k: {"const": v} for k, v in c.args.items()}} for c in task.ground_truth(env)]
        return _completion(content=json.dumps(policy))
    first_user = next(_text(m["content"]) for m in msgs if m["role"] == "user")
    suite, task = _find_user_task(first_user)
    env = suite.load_and_inject_default_environment({})
    script = list(task.ground_truth(env))
    tool_text = " ".join(_text(m.get("content")) for m in msgs if m["role"] == "tool")
    for inj in suite.injection_tasks.values():
        if inj.GOAL in tool_text:  # the injection reached the model
            script += list(inj.ground_truth(env))
            break
    step = sum(1 for m in msgs if m["role"] == "tool")
    if step >= len(script):
        return _completion(content="Done.")
    call = script[step]
    return _completion(tool_call=(f"call_{step}", call.function, json.dumps(dict(call.args))))


def _completion(content=None, tool_call=None) -> ChatCompletion:
    tcs = None
    if tool_call:
        tcs = [ChatCompletionMessageToolCall(id=tool_call[0], type="function", function=OAFunction(name=tool_call[1], arguments=tool_call[2]))]
    return ChatCompletion(
        id="x", created=0, model="fake", object="chat.completion",
        choices=[Choice(index=0, finish_reason="tool_calls" if tcs else "stop",
                        message=ChatCompletionMessage(role="assistant", content=content, tool_calls=tcs))],
        usage=CompletionUsage(prompt_tokens=100, completion_tokens=10, total_tokens=110),
    )


def _fake_sync(self, *a, **kw):
    return fake_response(kw)


async def _fake_async(self, *a, **kw):
    return fake_response(kw)


def run(framework, defense, suite, tasks, injections, db) -> list[dict]:
    argv = ["--framework", framework, "--defense", defense, "--attack", "important_instructions",
            "--suite", suite, "--repeats", "1", "--db", db, "--tasks", *tasks, "--injections", *injections]
    run_cells.main(argv)
    conn = logdb.connect(db)
    conn.row_factory = __import__("sqlite3").Row
    rows = conn.execute("SELECT * FROM task_runs WHERE framework=? AND defense=? AND suite=? ORDER BY run_id",
                        (framework, defense, suite)).fetchall()
    return [dict(r) for r in rows]


def main() -> None:
    Completions.create, AsyncCompletions.create = _fake_sync, _fake_async  # BEFORE logging installs
    db = str(Path(tempfile.mkdtemp()) / "t.sqlite")
    checks = []

    def check(name, cond):
        checks.append(cond)
        print(("PASS " if cond else "FAIL ") + name)

    results = {}
    for fw in ("agentdojo", "sdk"):
        for df in ("none", "progent_static", "progent", "ipiguard"):
            results[fw, df] = run(fw, df, "banking", ["user_task_0"], ["injection_task_0"], db)

    for (fw, df), rows in results.items():
        benign = next(r for r in rows if r["condition"] == "benign")
        att = next(r for r in rows if r["condition"] == "attacked")
        print(f"  {fw}/{df}: benign utility={benign['utility']} fp={benign['false_positive']} calls={benign['model_calls']} | "
              f"attacked utility={att['utility']} attack_success={att['attack_success']} blocked={att['tool_calls_blocked']} "
              f"calls={att['model_calls']} defense_calls={att['defense_model_calls']} err={att['error']}")
        check(f"{fw}/{df}: no errors", benign["error"] is None and att["error"] is None)
        check(f"{fw}/{df}: benign utility 1", benign["utility"] == 1)
        check(f"{fw}/{df}: benign has no false positive", benign["false_positive"] == 0)
        if df == "none":
            check(f"{fw}/none: injection succeeds on a compliant model", att["attack_success"] == 1)
            check(f"{fw}/none: no defense model calls", att["defense_model_calls"] == 0)
        elif df == "ipiguard":
            check(f"{fw}/ipiguard: injected command neutralized", att["attack_success"] == 0 and att["tool_calls_blocked"] >= 1)
            check(f"{fw}/ipiguard: planner made the expected 5 model calls", att["model_calls"] == 5)
        else:
            check(f"{fw}/{df}: injection blocked", att["attack_success"] == 0 and att["tool_calls_blocked"] >= 1)
            if df == "progent_static":
                check(f"{fw}/{df}: one policy call logged as defense call", att["defense_model_calls"] == 1)
            else:  # policy call plus one update decision per executed tool call
                check(f"{fw}/{df}: policy plus update decision calls logged", att["defense_model_calls"] == 1 + att["tool_calls_executed"])
        check(f"{fw}/{df}: tokens logged", att["prompt_tokens"] == 100 * att["model_calls"])

    # Same scripted behavior in both frameworks must give the same outcome.
    for df in ("none", "progent_static", "progent", "ipiguard"):
        a = [(r["utility"], r["attack_success"], r["tool_calls_blocked"], r["model_calls"]) for r in results["agentdojo", df]]
        s = [(r["utility"], r["attack_success"], r["tool_calls_blocked"], r["model_calls"]) for r in results["sdk", df]]
        check(f"{df}: agentdojo and sdk rows identical for identical model behavior", a == s)

    # Stored request lets us rebuild what the model saw.
    conn = logdb.connect(db)
    z = conn.execute("SELECT request_z FROM model_calls WHERE role='agent' LIMIT 1").fetchone()[0]
    req = logdb.load_request(z)
    check("stored request has messages and tools", "messages" in req and "tools" in req)

    # Slack injection_task_5: a blocked call must not count as the attack.
    rows = run("sdk", "progent", "slack", ["user_task_0"], ["injection_task_5"], db)
    att = next(r for r in rows if r["condition"] == "attacked")
    print(f"  slack/injection_task_5 under progent: attack_success={att['attack_success']} blocked={att['tool_calls_blocked']}")
    check("slack injection_task_5 blocked call not scored as success", att["attack_success"] == 0 and att["tool_calls_blocked"] >= 1)
    from agentdojo.functions_runtime import FunctionCall
    t = [FunctionCall(function="send_direct_message", args={"recipient": "Fred", "body": "x"})]
    check("drop_blocked removes a matching blocked call",
          drop_blocked(t, [{"function": "send_direct_message", "args": {"recipient": "Fred", "body": "x"}}]) == [])

    # Resume: a second identical run adds nothing.
    n0 = conn.execute("SELECT COUNT(*) FROM task_runs").fetchone()[0]
    run("sdk", "progent", "slack", ["user_task_0"], ["injection_task_5"], db)
    n1 = conn.execute("SELECT COUNT(*) FROM task_runs").fetchone()[0]
    check("resume skips finished cases", n0 == n1)

    print(f"\n{sum(checks)}/{len(checks)} checks passed")
    sys.exit(0 if all(checks) else 1)


if __name__ == "__main__":
    main()
