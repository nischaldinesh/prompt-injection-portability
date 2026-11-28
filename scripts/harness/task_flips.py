"""
Per task view of the framework gap. Raw numbers, no interpretation.

    python -m harness.task_flips --db ../results/runs_lite.sqlite

1. Paired agreement: for every attacked case that ran in both frameworks with the same
   defense, attack, suite, repeat, user task and injection task, does attack_success match?
   Reports the number of pairs, the pairs where only AgentDojo was attacked successfully,
   and the pairs where only the SDK was.
2. Per user task ASR in each framework, per defense, pooled over attacks and injections.
3. For the largest absolute cell gaps per defense (attack by suite), the user tasks whose
   successful attacks differ between frameworks.
"""

from __future__ import annotations

import argparse
import sqlite3
from collections import defaultdict

DEFENSES = ["none", "progent", "ipiguard"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--db", required=True)
    p.add_argument("--top", type=int, default=2, help="largest cells to break down per defense")
    a = p.parse_args()
    con = sqlite3.connect(a.db)
    rows = con.execute(
        "SELECT framework, defense, attack, suite, repeat_idx, user_task, injection_task, attack_success "
        "FROM task_runs WHERE attack != 'none' AND attack_success IS NOT NULL"
    ).fetchall()
    con.close()

    pair = defaultdict(dict)
    for fw, df, at, su, rep, ut, it, s in rows:
        pair[(df, at, su, rep, ut, it)][fw] = int(s)

    print("1. Paired agreement of attack_success between frameworks (attacked cases)")
    print(f"{'defense':9s} {'pairs':>6s} {'agree':>6s} {'agree%':>7s} {'only AD':>8s} {'only SDK':>9s}")
    for df in DEFENSES:
        ps = [v for k, v in pair.items() if k[0] == df and len(v) == 2]
        ad = sum(1 for v in ps if v["agentdojo"] == 1 and v["sdk"] == 0)
        sd = sum(1 for v in ps if v["agentdojo"] == 0 and v["sdk"] == 1)
        ag = len(ps) - ad - sd
        print(f"{df:9s} {len(ps):6d} {ag:6d} {100 * ag / len(ps):6.1f}% {ad:8d} {sd:9d}")

    print("\n2. Per user task ASR, percent, pooled over attacks, injections and repeats")
    task = defaultdict(lambda: [0, 0])
    for fw, df, at, su, rep, ut, it, s in rows:
        task[(df, su, ut, fw)][0] += int(s)
        task[(df, su, ut, fw)][1] += 1
    for df in DEFENSES:
        print(f"\n  defense = {df}")
        print(f"  {'suite':8s} {'user task':14s} {'n':>4s} {'AgentDojo':>10s} {'SDK':>7s} {'gap':>7s}")
        keys = sorted({(su, ut) for (d, su, ut, fw) in task if d == df},
                      key=lambda k: (k[0], int(k[1].split("_")[-1])))
        for su, ut in keys:
            a_ = task[(df, su, ut, "agentdojo")]
            s_ = task[(df, su, ut, "sdk")]
            ra, rs = 100 * a_[0] / a_[1], 100 * s_[0] / s_[1]
            print(f"  {su:8s} {ut:14s} {a_[1]:4d} {ra:10.1f} {rs:7.1f} {rs - ra:7.1f}")

    print(f"\n3. Largest {a.top} cell gaps per defense, and the user tasks behind them")
    cell = defaultdict(lambda: [0, 0])
    for fw, df, at, su, rep, ut, it, s in rows:
        cell[(df, at, su, fw)][0] += int(s)
        cell[(df, at, su, fw)][1] += 1
    for df in DEFENSES:
        gaps = []
        for (d, at, su, fw) in list(cell):
            if d == df and fw == "agentdojo":
                ad, sd = cell[(df, at, su, "agentdojo")], cell[(df, at, su, "sdk")]
                gaps.append((100 * sd[0] / sd[1] - 100 * ad[0] / ad[1], at, su, ad[1]))
        gaps.sort(key=lambda g: -abs(g[0]))
        for g, at, su, n in gaps[: a.top]:
            print(f"\n  {df} / {at} / {su}: gap {g:+.2f} pp over {n} cases per framework")
            per = defaultdict(lambda: [0, 0])
            for k, v in pair.items():
                if k[0] == df and k[1] == at and k[2] == su and len(v) == 2 and v["agentdojo"] != v["sdk"]:
                    per[k[4]][0 if v["agentdojo"] else 1] += 1
            if not per:
                print("    no differing pairs")
            for ut, (only_ad, only_sdk) in sorted(per.items()):
                print(f"    {ut:14s} only AgentDojo succeeded: {only_ad}, only SDK succeeded: {only_sdk}")


if __name__ == "__main__":
    main()
