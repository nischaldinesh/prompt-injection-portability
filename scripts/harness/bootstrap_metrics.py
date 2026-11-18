"""95% confidence intervals for every headline metric, per defense and framework.

Run from scripts/:  python -m harness.bootstrap_metrics --db ../results/runs.sqlite
Method: percentile bootstrap, resampling user tasks within each suite (the independent unit,
because repeats at temperature 0 are not independent). The same resample is used for both
frameworks, so each gap (SDK minus AgentDojo) is a paired difference.
Metrics: ASR (attacked cases), utility under attack, benign utility, all in percent.
"""
import argparse
import sqlite3
from collections import defaultdict

import numpy as np

SUITES = ["banking", "slack"]
DEFENSES = ["none", "progent", "ipiguard"]
FRAMEWORKS = ["agentdojo", "sdk"]
METRICS = ["asr", "util_attack", "util_benign"]


def load(db):
    con = sqlite3.connect(db)
    rows = con.execute("select framework, defense, suite, attack, user_task, utility, attack_success from task_runs").fetchall()
    con.close()
    agg = defaultdict(lambda: [0.0, 0])  # (metric, fw, df, suite, task) -> [sum, n]
    tasks = defaultdict(set)
    for fw, df, su, at, ut, u, a in rows:
        tasks[su].add(ut)
        if at == "none":
            if u is not None:
                k = ("util_benign", fw, df, su, ut); agg[k][0] += u; agg[k][1] += 1
        else:
            if u is not None:
                k = ("util_attack", fw, df, su, ut); agg[k][0] += u; agg[k][1] += 1
            if a is not None:
                k = ("asr", fw, df, su, ut); agg[k][0] += a; agg[k][1] += 1
    return agg, {s: sorted(t) for s, t in tasks.items()}


def estimate(agg, tasks, mult):
    out = {}
    for m in METRICS:
        for fw in FRAMEWORKS:
            for df in DEFENSES:
                s = n = 0.0
                for su in SUITES:
                    for i, ut in enumerate(tasks[su]):
                        v = agg.get((m, fw, df, su, ut))
                        if v:
                            s += mult[su][i] * v[0]; n += mult[su][i] * v[1]
                out[(m, fw, df)] = 100 * s / n if n else float("nan")
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--db", required=True)
    p.add_argument("--reps", type=int, default=10000)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    agg, tasks = load(a.db)
    rng = np.random.default_rng(a.seed)
    obs = estimate(agg, tasks, {s: np.ones(len(t)) for s, t in tasks.items()})
    boots = defaultdict(list)
    for _ in range(a.reps):
        mult = {s: rng.multinomial(len(t), np.ones(len(t)) / len(t)).astype(float) for s, t in tasks.items()}
        st = estimate(agg, tasks, mult)
        for m in METRICS:
            for df in DEFENSES:
                for fw in FRAMEWORKS:
                    boots[(m, fw, df)].append(st[(m, fw, df)])
                boots[(m, "gap", df)].append(st[(m, "sdk", df)] - st[(m, "agentdojo", df)])
    ci = lambda v: (np.percentile(v, 2.5), np.percentile(v, 97.5))
    print(f"user tasks per suite: { {s: len(t) for s, t in tasks.items()} }, resamples: {a.reps}")
    print("All values in percent. Gap = SDK minus AgentDojo, in points. Brackets are 95% intervals.\n")
    for m in METRICS:
        print(f"== {m} ==")
        print(f"{'defense':9s} {'AgentDojo':>22s} {'SDK':>22s} {'gap':>22s}")
        for df in DEFENSES:
            cells = []
            for fw in FRAMEWORKS:
                lo, hi = ci(boots[(m, fw, df)])
                cells.append(f"{obs[(m, fw, df)]:5.1f} [{lo:5.1f},{hi:5.1f}]")
            g = obs[(m, "sdk", df)] - obs[(m, "agentdojo", df)]
            lo, hi = ci(boots[(m, "gap", df)])
            cells.append(f"{g:5.1f} [{lo:5.1f},{hi:5.1f}]")
            print(f"{df:9s} {cells[0]:>22s} {cells[1]:>22s} {cells[2]:>22s}")
        print()


if __name__ == "__main__":
    main()
