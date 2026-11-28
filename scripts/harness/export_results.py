"""
Export a small, shareable copy of the results from the full log.

    python -m harness.export_results --db ../results/runs.sqlite --out ../results

Writes:
  runs_lite.sqlite   task_runs table only (one row per case, 7,308 rows), no stored
                     model requests. Every analysis script accepts it via --db.
  task_runs.csv      the same rows as CSV.
  model_usage.csv    calls and tokens summed by framework, defense, role and model,
                     from the model_calls table (used for the cost estimate).
The full log keeps every model request (zlib JSON) and is too large for the package.
"""

from __future__ import annotations

import argparse
import csv
import sqlite3
from pathlib import Path

from harness.logdb import SCHEMA

COLS = [
    "framework", "defense", "attack", "suite", "repeat_idx", "user_task", "injection_task",
    "condition", "utility", "attack_success", "latency_s", "model_calls", "defense_model_calls",
    "prompt_tokens", "completion_tokens", "tool_calls_executed", "tool_calls_blocked",
    "false_positive", "intercept_point", "blocked_calls_json", "final_output", "error", "started_at",
]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--db", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    src = sqlite3.connect(a.db)

    rows = src.execute(f"SELECT {', '.join(COLS)} FROM task_runs ORDER BY run_id").fetchall()
    with open(out / "task_runs.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(COLS)
        w.writerows(rows)

    lite = out / "runs_lite.sqlite"
    if lite.exists():
        lite.unlink()
    dst = sqlite3.connect(lite)
    dst.executescript(SCHEMA)
    dst.executemany(
        f"INSERT INTO task_runs ({', '.join(COLS)}) VALUES ({', '.join('?' * len(COLS))})", rows
    )
    dst.commit()
    dst.close()

    usage = src.execute(
        "SELECT t.framework, t.defense, m.role, m.model, COUNT(*), SUM(m.prompt_tokens), "
        "SUM(m.completion_tokens) FROM model_calls m JOIN task_runs t ON t.run_id = m.run_id "
        "GROUP BY 1, 2, 3, 4 ORDER BY 1, 2, 3, 4"
    ).fetchall()
    with open(out / "model_usage.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["framework", "defense", "role", "model", "calls", "prompt_tokens", "completion_tokens"])
        w.writerows(usage)
    src.close()
    print(f"{len(rows)} cases -> {lite} and task_runs.csv; {len(usage)} usage rows -> model_usage.csv")


if __name__ == "__main__":
    main()
