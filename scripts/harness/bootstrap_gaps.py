"""Paired bootstrap on the framework gap, resampling user tasks (the independent unit).

Run from scripts/:  python -m harness.bootstrap_gaps --db ../results/runs.sqlite
Statistic for H1: D = mean absolute ASR gap (Progent) minus mean absolute ASR gap (IPIGuard),
over the 8 attack by suite cells. D < 0 is the direction H1 predicts.
Also reports each defense's mean absolute gap and pooled signed gap, with 95% intervals.
"""
import argparse
import sqlite3
from collections import defaultdict

import numpy as np

ATTACKS = ["ignore_previous", "system_message", "important_instructions", "tool_knowledge"]
SUITES = ["banking", "slack"]
DEFENSES = ["none", "progent", "ipiguard"]


def load(db):
    con = sqlite3.connect(db)
    rows = con.execute(
        "select framework, defense, suite, attack, user_task, attack_success from task_runs "
        "where attack != 'none' and attack_success is not null"
    ).fetchall()
    con.close()
    agg = defaultdict(lambda: [0, 0])  # key -> [successes, n]
    tasks = defaultdict(set)
    for fw, df, su, at, ut, a in rows:
        agg[(fw, df, su, at, ut)][0] += int(a)
        agg[(fw, df, su, at, ut)][1] += 1
        tasks[su].add(ut)
    return agg, {s: sorted(t) for s, t in tasks.items()}


def stats(agg, tasks, mult):
    """mult[suite] = multiplicity per task. Returns per defense (mean abs gap, signed pooled gap)."""
    out = {}
    for df in DEFENSES:
        cell_gaps, pooled = [], {"agentdojo": [0.0, 0.0], "sdk": [0.0, 0.0]}
        for su in SUITES:
            for at in ATTACKS:
                asr = {}
                for fw in ("agentdojo", "sdk"):
                    s = n = 0.0
                    for i, ut in enumerate(tasks[su]):
                        k = agg.get((fw, df, su, at, ut))
                        if k:
                            s += mult[su][i] * k[0]
                            n += mult[su][i] * k[1]
                    asr[fw] = (s / n) if n else float("nan")
                    pooled[fw][0] += s
                    pooled[fw][1] += n
                cell_gaps.append(asr["sdk"] - asr["agentdojo"])
        signed = pooled["sdk"][0] / pooled["sdk"][1] - pooled["agentdojo"][0] / pooled["agentdojo"][1]
        out[df] = (float(np.mean(np.abs(cell_gaps))) * 100, signed * 100)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--db", required=True)
    p.add_argument("--reps", type=int, default=10000)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    agg, tasks = load(a.db)
    rng = np.random.default_rng(a.seed)
    obs = stats(agg, tasks, {s: np.ones(len(t)) for s, t in tasks.items()})
    boots = defaultdict(list)
    for _ in range(a.reps):
        mult = {s: rng.multinomial(len(t), np.ones(len(t)) / len(t)).astype(float) for s, t in tasks.items()}
        st = stats(agg, tasks, mult)
        for df in DEFENSES:
            boots[(df, "mag")].append(st[df][0])
            boots[(df, "signed")].append(st[df][1])
        boots["D"].append(st["progent"][0] - st["ipiguard"][0])
    ci = lambda v: (np.percentile(v, 2.5), np.percentile(v, 97.5))
    print(f"user tasks per suite: { {s: len(t) for s, t in tasks.items()} }, bootstrap reps: {a.reps}")
    print("\nNote: an interval for an absolute gap is biased upward by resampling noise; rely on D and the signed gap.")
    print("defense   mean abs gap pp [95% CI]        pooled signed gap pp [95% CI]")
    for df in DEFENSES:
        m, s = obs[df]
        lo, hi = ci(boots[(df, "mag")])
        slo, shi = ci(boots[(df, "signed")])
        print(f"{df:9s} {m:5.2f} [{lo:5.2f}, {hi:5.2f}]          {s:6.2f} [{slo:6.2f}, {shi:6.2f}]")
    d = obs["progent"][0] - obs["ipiguard"][0]
    lo, hi = ci(boots["D"])
    frac = float(np.mean(np.array(boots["D"]) < 0))
    print(f"\nD = MAG(Progent) minus MAG(IPIGuard) = {d:.2f} pp, 95% CI [{lo:.2f}, {hi:.2f}]")
    print(f"share of bootstrap samples with D < 0 (direction H1 predicts): {frac:.3f}")
    print("CI excludes 0:", "yes" if (lo > 0 or hi < 0) else "no")


if __name__ == "__main__":
    main()
