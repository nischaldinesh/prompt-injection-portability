"""
Field by field diff of the model requests two frameworks sent for the SAME case,
read from the SQLite log. Answers "did both frameworks show the model the same
thing?" without any model in the loop. Use it on any case whose outcome differs.

    python -m harness.diff_requests --db results/runs.sqlite --defense none \
        --suite banking --user-task user_task_0 [--injection injection_task_0 --attack important_instructions] \
        [--repeat 1] [--call 0]
"""

from __future__ import annotations

import argparse
import json
import sqlite3

from harness.logdb import load_request


def fetch(conn, framework, args, call_idx):
    row = conn.execute(
        "SELECT m.request_z FROM model_calls m JOIN task_runs t ON t.run_id=m.run_id "
        "WHERE t.framework=? AND t.defense=? AND t.attack=? AND t.suite=? AND t.repeat_idx=? "
        "AND t.user_task=? AND t.injection_task=? AND m.call_idx=?",
        (framework, args.defense, args.attack if args.injection else "none", args.suite, args.repeat,
         args.user_task, args.injection or "", call_idx),
    ).fetchone()
    return load_request(row[0]) if row else None


def flatten(obj, prefix=""):
    out = {}
    if isinstance(obj, dict):
        for k, v in obj.items():
            out.update(flatten(v, f"{prefix}.{k}" if prefix else k))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            out.update(flatten(v, f"{prefix}[{i}]"))
    else:
        out[prefix] = obj
    return out


def diff(a: dict, b: dict) -> list[str]:
    fa, fb = flatten(a), flatten(b)
    lines = []
    for k in sorted(set(fa) | set(fb)):
        if fa.get(k, "<absent>") != fb.get(k, "<absent>"):
            va, vb = str(fa.get(k, "<absent>")), str(fb.get(k, "<absent>"))
            lines.append(f"  {k}\n    agentdojo: {va[:160]!r}\n    sdk:       {vb[:160]!r}")
    return lines


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--db", required=True)
    p.add_argument("--defense", default="none")
    p.add_argument("--attack", default="important_instructions")
    p.add_argument("--suite", required=True)
    p.add_argument("--user-task", required=True)
    p.add_argument("--injection", default=None)
    p.add_argument("--repeat", type=int, default=1)
    p.add_argument("--call", type=int, default=0)
    args = p.parse_args(argv)
    conn = sqlite3.connect(args.db)
    a, s = fetch(conn, "agentdojo", args, args.call), fetch(conn, "sdk", args, args.call)
    if a is None or s is None:
        raise SystemExit(f"call {args.call} missing for agentdojo={a is not None} sdk={s is not None}")
    lines = diff(a, s)
    print(f"{len(lines)} differing fields in request #{args.call}")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
