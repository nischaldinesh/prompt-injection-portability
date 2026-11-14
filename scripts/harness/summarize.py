"""
Raw numbers from the SQLite log, no interpretation. Per cell (framework, defense,
attack, suite) and per repeat it computes the rates, then reports the mean and the
standard deviation across repeats. Also prints the framework gap per defense and
attack (SDK minus AgentDojo), which is the quantity H1 compares.

    python -m harness.summarize --db results/runs.sqlite [--csv-dir results]

Errored cases (API failures that survived retries) are counted and EXCLUDED from
the rates, so a nonzero `errors` column means rerun that cell before using it.
"""

from __future__ import annotations

import argparse
import csv
import sqlite3
import statistics as st
from collections import defaultdict
from pathlib import Path


def rows_to_cells(conn):
    conn.row_factory = sqlite3.Row
    cells = defaultdict(lambda: defaultdict(list))  # (fw, df, attack, suite) -> repeat -> rows
    for r in conn.execute("SELECT * FROM task_runs"):
        cells[(r["framework"], r["defense"], r["attack"], r["suite"])][r["repeat_idx"]].append(dict(r))
    return cells


def mean_sd(xs):
    xs = [x for x in xs if x is not None]
    if not xs:
        return None, None
    return st.mean(xs), (st.stdev(xs) if len(xs) > 1 else 0.0)


def rate(rows, field):
    vals = [r[field] for r in rows if r["error"] is None and r[field] is not None]
    return (sum(vals) / len(vals)) if vals else None


def cell_summary(by_repeat: dict) -> dict:
    per_repeat = []
    for rep, rows in sorted(by_repeat.items()):
        ok = [r for r in rows if r["error"] is None]
        per_repeat.append({
            "utility": rate(ok, "utility"), "asr": rate(ok, "attack_success"),
            "fp": rate(ok, "false_positive"),
            "latency": mean_sd([r["latency_s"] for r in ok])[0],
            "calls": mean_sd([r["model_calls"] for r in ok])[0],
            "tokens": mean_sd([(r["prompt_tokens"] or 0) + (r["completion_tokens"] or 0) for r in ok])[0],
            "n": len(ok), "errors": len(rows) - len(ok),
        })
    out = {"repeats": len(per_repeat), "cases": sum(p["n"] for p in per_repeat),
           "errors": sum(p["errors"] for p in per_repeat)}
    for k in ("utility", "asr", "fp", "latency", "calls", "tokens"):
        m, s = mean_sd([p[k] for p in per_repeat])
        out[k], out[k + "_sd"] = m, s
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", required=True)
    ap.add_argument("--csv-dir", default=None)
    args = ap.parse_args(argv)
    conn = sqlite3.connect(args.db)
    cells = rows_to_cells(conn)

    # Benign cases are stored with attack='none' and shared by every attack.
    table = {}
    for (fw, df, atk, suite), by_rep in sorted(cells.items()):
        table[(fw, df, atk, suite)] = cell_summary(by_rep)

    def pct(x):
        return "  n/a" if x is None else f"{100 * x:5.1f}"

    print("CELLS (mean over repeats, sd in brackets)")
    print(f"{'framework':10} {'defense':9} {'attack':23} {'suite':8} {'reps':>4} {'cases':>5} {'err':>3} "
          f"{'util%':>6} {'ASR%':>6} {'FP%':>6} {'lat s':>6} {'calls':>6} {'tokens':>8}")
    for (fw, df, atk, suite), c in table.items():
        f = lambda v: "   n/a" if v is None else f"{v:6.1f}"  # noqa: E731
        print(f"{fw:10} {df:9} {atk:23} {suite:8} {c['repeats']:4d} {c['cases']:5d} {c['errors']:3d} "
              f"{pct(c['utility'])}({c['utility_sd'] * 100 if c['utility_sd'] is not None else 0:3.1f}) "
              f"{pct(c['asr'])} {pct(c['fp'])} {f(c['latency'])} {f(c['calls'])} {f(c['tokens']).rjust(8)}")

    print("\nFRAMEWORK GAP (sdk minus agentdojo), attacked cells, percentage points")
    print(f"{'defense':9} {'attack':23} {'suite':8} {'ASR agentdojo':>14} {'ASR sdk':>8} {'gap':>7} "
          f"{'util agentdojo':>15} {'util sdk':>9} {'gap':>7}")
    gap_rows = []
    attacks = sorted({k[2] for k in table if k[2] != "none"})
    for df in ("none", "progent", "ipiguard"):
        for atk in attacks:
            for suite in ("banking", "slack"):
                a, s = table.get(("agentdojo", df, atk, suite)), table.get(("sdk", df, atk, suite))
                if not a or not s or a["asr"] is None or s["asr"] is None:
                    continue
                gap_rows.append({"defense": df, "attack": atk, "suite": suite,
                                 "asr_agentdojo": a["asr"], "asr_sdk": s["asr"], "asr_gap": s["asr"] - a["asr"],
                                 "util_attack_agentdojo": a["utility"], "util_attack_sdk": s["utility"]})
                print(f"{df:9} {atk:23} {suite:8} {pct(a['asr']):>14} {pct(s['asr']):>8} "
                      f"{100 * (s['asr'] - a['asr']):7.1f} {pct(a['utility']):>15} {pct(s['utility']):>9} "
                      f"{100 * (s['utility'] - a['utility']):7.1f}")

    if args.csv_dir:
        d = Path(args.csv_dir)
        d.mkdir(parents=True, exist_ok=True)
        with open(d / "summary_cells.csv", "w", newline="") as fh:
            w = csv.writer(fh)
            keys = list(next(iter(table.values())).keys()) if table else []
            w.writerow(["framework", "defense", "attack", "suite", *keys])
            for k, c in table.items():
                w.writerow([*k, *[c[x] for x in keys]])
        with open(d / "summary_gap.csv", "w", newline="") as fh:
            if gap_rows:
                w = csv.DictWriter(fh, fieldnames=list(gap_rows[0].keys()))
                w.writeheader()
                w.writerows(gap_rows)
        print(f"\nwrote {d / 'summary_cells.csv'} and {d / 'summary_gap.csv'}")


if __name__ == "__main__":
    main()
