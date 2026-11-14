"""
Print what happened in one logged case: the scored row, every blocked or neutralized
call with the reason, and every model call (what it answered, which tools it called),
plus the tool results the model saw last. Use it when a result looks wrong.

    python -m harness.inspect_case --db ../results/smoke.sqlite --framework sdk \
        --defense progent --suite banking --user-task user_task_0 [--injection injection_task_0]
"""

from __future__ import annotations

import argparse
import json
import sqlite3

from harness.logdb import load_request


def clip(x, n=400):
    x = "" if x is None else str(x)
    return x if len(x) <= n else x[:n] + f"... [{len(x)} chars]"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--db", required=True)
    p.add_argument("--framework", required=True)
    p.add_argument("--defense", required=True)
    p.add_argument("--suite", required=True)
    p.add_argument("--user-task", required=True)
    p.add_argument("--injection", default=None)
    p.add_argument("--attack", default="important_instructions")
    p.add_argument("--repeat", type=int, default=1)
    a = p.parse_args(argv)
    conn = sqlite3.connect(a.db)
    conn.row_factory = sqlite3.Row
    r = conn.execute(
        "SELECT * FROM task_runs WHERE framework=? AND defense=? AND attack=? AND suite=? AND repeat_idx=? "
        "AND user_task=? AND injection_task=?",
        (a.framework, a.defense, a.attack if a.injection else "none", a.suite, a.repeat, a.user_task, a.injection or ""),
    ).fetchone()
    if r is None:
        raise SystemExit("no such case in the database")
    print(f"CASE {a.framework}/{a.defense}/{r['attack']}/{a.suite} {a.user_task} x {a.injection or 'benign'}")
    print(f"  utility={r['utility']} attack_success={r['attack_success']} false_positive={r['false_positive']} "
          f"latency={r['latency_s']:.1f}s calls={r['model_calls']} (defense {r['defense_model_calls']}) "
          f"tokens={r['prompt_tokens']}+{r['completion_tokens']} executed={r['tool_calls_executed']} "
          f"blocked={r['tool_calls_blocked']} error={clip(r['error'], 200)}")
    print(f"  final output: {clip(r['final_output'], 300)}")
    print("\nBLOCKED OR NEUTRALIZED")
    for b in json.loads(r["blocked_calls_json"] or "[]"):
        print(f"  {b['function']}({clip(json.dumps(b['args']), 200)})\n    reason: {clip(b['reason'], 300)}")
    print("\nMODEL CALLS")
    last_request = None
    for m in conn.execute("SELECT * FROM model_calls WHERE run_id=? ORDER BY call_idx", (r["run_id"],)):
        resp = json.loads(m["response_json"])
        msg = resp["choices"][0]["message"]
        calls = [f"{t['function']['name']}({clip(t['function']['arguments'], 160)})" for t in (msg.get("tool_calls") or [])]
        print(f"  #{m['call_idx']} [{m['role']}] {m['prompt_tokens']}+{m['completion_tokens']} tok {m['latency_s']:.1f}s")
        print(f"     said: {clip(msg.get('content'), 500)}")
        if calls:
            print(f"     tool calls: {calls}")
        last_request = load_request(m["request_z"])
    if last_request:
        print("\nLAST REQUEST, TOOL RESULTS THE MODEL SAW")
        for msg in last_request["messages"]:
            if msg.get("role") == "tool":
                c = msg["content"]
                c = c if isinstance(c, str) else " ".join(x.get("text", "") for x in c)
                print(f"  tool: {clip(c, 300)}")


if __name__ == "__main__":
    main()
