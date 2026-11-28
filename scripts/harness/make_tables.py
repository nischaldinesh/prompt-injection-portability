"""
LaTeX tables for the report, generated from the results files so no number is retyped.

    python -m harness.make_tables --results ../results --out ../report/tables

Reads summary_cells.csv, summary_gap.csv, bootstrap_gaps.txt, bootstrap_metrics.txt,
model_usage.csv and runs_lite.sqlite. Writes one .tex file per table.
"""

from __future__ import annotations

import argparse
import csv
import re
import sqlite3
from collections import defaultdict
from pathlib import Path

DEF = ["none", "progent", "ipiguard"]
DL = {"none": "Undefended", "progent": "Progent", "ipiguard": "IPIGuard"}
ATT = ["ignore_previous", "system_message", "important_instructions", "tool_knowledge"]
AL = {"ignore_previous": "Ignore previous", "system_message": "System message",
      "important_instructions": "Important instr.", "tool_knowledge": "Tool knowledge"}
PRICE = {"gpt-4o-mini-2024-07-18": (0.15, 0.60), "gpt-4o-2024-08-06": (2.50, 10.00)}


def f1(x):
    return f"{x:.1f}"


def signed(x, d=1):
    s = f"{x:+.{d}f}"
    return s.replace("-", "$-$")


def parse_metrics(path):
    out = {}
    metric = None
    for line in open(path):
        m = re.match(r"== (\w+) ==", line)
        if m:
            metric = m.group(1)
            continue
        m = re.match(r"(none|progent|ipiguard)\s+(.*)", line)
        if m and metric:
            nums = [float(v) for v in re.findall(r"-?\d+\.\d+", m.group(2))]
            out[(metric, m.group(1))] = nums  # ad, lo, hi, sdk, lo, hi, gap, lo, hi
    return out


def parse_gaps(path):
    txt = open(path).read()
    rows = {}
    for d in DEF:
        m = re.search(rf"^{d}\s+(.*)$", txt, re.M)
        rows[d] = [float(v) for v in re.findall(r"-?\d+\.\d+", m.group(1))]  # mag lo hi signed lo hi
    m = re.search(r"D = .*= (-?\d+\.\d+) pp, 95% CI \[(-?\d+\.\d+), (-?\d+\.\d+)\]", txt)
    share = re.search(r"D < 0.*: (\d\.\d+)", txt).group(1)
    return rows, tuple(float(v) for v in m.groups()), float(share)


def table_wrap(name, caption, label, colspec, header, body, star=False):
    env = "table*" if star else "table"
    return (f"\\begin{{{env}}}[t]\n\\centering\n\\caption{{{caption}}}\n\\label{{{label}}}\n"
            f"\\footnotesize\n\\setlength{{\\tabcolsep}}{{3pt}}\n\\begin{{tabular}}{{{colspec}}}\n\\hline\n"
            f"{header} \\\\\n\\hline\n{body}\n\\hline\n\\end{{tabular}}\n\\end{{{env}}}\n")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    R = Path(a.results)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    met = parse_metrics(R / "bootstrap_metrics.txt")
    gaps, D, share = parse_gaps(R / "bootstrap_gaps.txt")
    cells = list(csv.DictReader(open(R / "summary_cells.csv")))
    gapcsv = {(r["defense"], r["attack"], r["suite"]): r for r in csv.DictReader(open(R / "summary_gap.csv"))}

    # Table: pooled results with 95% intervals
    body = []
    for metric, name in (("asr", "ASR"), ("util_attack", "Utility under attack"), ("util_benign", "Benign utility")):
        for d in DEF:
            v = met[(metric, d)]
            body.append(f"{name if d == 'none' else ''} & {DL[d]} & {f1(v[0])} [{f1(v[1])}, {f1(v[2])}] & "
                        f"{f1(v[3])} [{f1(v[4])}, {f1(v[5])}] & {signed(v[6])} [{signed(v[7])}, {signed(v[8])}] \\\\")
        if metric != "util_benign":
            body.append("\\hline")
    (out / "tab_pooled.tex").write_text(table_wrap(
        "pooled", "Pooled results per defense and framework, in percent, with 95\\% bootstrap intervals "
        "(10{,}000 resamples of the 14 user tasks, seed 0). Gap is SDK minus AgentDojo in points. "
        "Attacked rows pool 4 attacks and both suites (1{,}176 case runs per entry); benign rows pool "
        "42 case runs (14 tasks $\\times$ 3 repeats).",
        "tab:pooled", "llccc", "Metric & Defense & AgentDojo & Agents SDK & Gap", "\n".join(body), star=True))

    # Table: per cell ASR gaps
    body = []
    for s in ("banking", "slack"):
        for at in ATT:
            row = [f"{s.capitalize()} & {AL[at]}"]
            for d in DEF:
                g = gapcsv[(d, at, s)]
                row.append(f"{100 * float(g['asr_agentdojo']):.1f} & {100 * float(g['asr_sdk']):.1f} & "
                           f"{signed(100 * float(g['asr_gap']))}")
            body.append(" & ".join(row) + " \\\\")
    hdr = ("Suite & Attack & \\multicolumn{3}{c}{Undefended} & \\multicolumn{3}{c}{Progent} & "
           "\\multicolumn{3}{c}{IPIGuard} \\\\\n & & AD & SDK & Gap & AD & SDK & Gap & AD & SDK & Gap")
    (out / "tab_cells.tex").write_text(table_wrap(
        "cells", "ASR (\\%) per attack and suite. AD is AgentDojo; gap is SDK minus AgentDojo in points. "
        "Each entry covers 189 (Banking) or 105 (Slack) case runs.",
        "tab:cells", "llrrrrrrrrr", hdr, "\n".join(body), star=True))

    # Table: H1 statistics
    largest = {}
    for d in DEF:
        cand = [(abs(100 * float(gapcsv[(d, at, s)]["asr_gap"])), at, s) for at in ATT for s in ("banking", "slack")]
        largest[d] = max(cand)
    body = []
    for d in DEF:
        g = gaps[d]
        L = largest[d]
        body.append(f"{DL[d]} & {g[0]:.2f} & {L[0]:.2f} & {signed(g[3], 2)} [{signed(g[4], 2)}, {signed(g[5], 2)}] \\\\")
    body.append("\\hline")
    body.append(f"\\multicolumn{{4}}{{p{{0.95\\columnwidth}}}}{{$D$ = MAG(Progent) $-$ MAG(IPIGuard) = {signed(D[0], 2)} points, "
                f"95\\% interval [{signed(D[1], 2)}, {signed(D[2], 2)}]; share of resamples with $D<0$: {share:.3f}}} \\\\")
    (out / "tab_h1.tex").write_text(table_wrap(
        "h1", "Framework gap in ASR for H1, in points. MAG is the mean absolute gap over the 8 attack by suite "
        "cells; the signed gap pools all attacked cases. Brackets are 95\\% bootstrap intervals over user tasks.",
        "tab:h1", "lccc", "Defense & MAG & Largest cell gap & Signed pooled gap [95\\% CI]", "\n".join(body)))

    # Table: benign utility, false positives and cost
    ben = {(r["framework"], r["defense"], r["suite"]): r for r in cells if r["attack"] == "none"}
    cost = defaultdict(lambda: [0, 0.0, 0.0, 0.0])
    for r in cells:
        k = (r["framework"], r["defense"])
        n = int(r["cases"])
        cost[k][0] += n
        cost[k][1] += n * float(r["latency"])
        cost[k][2] += n * float(r["tokens"])
        cost[k][3] += n * float(r["calls"])
    body = []
    for fw, fl in (("agentdojo", "AgentDojo"), ("sdk", "Agents SDK")):
        for d in DEF:
            b, s = ben[(fw, d, "banking")], ben[(fw, d, "slack")]
            c = cost[(fw, d)]
            body.append(f"{fl if d == 'none' else ''} & {DL[d]} & {100 * float(b['utility']):.1f} & "
                        f"{100 * float(s['utility']):.1f} & {100 * float(b['fp']):.1f} & {100 * float(s['fp']):.1f} & "
                        f"{c[1] / c[0]:.1f} & {c[3] / c[0]:.1f} & {c[2] / c[0] / 1000:.1f} \\\\")
        if fw == "agentdojo":
            body.append("\\hline")
    hdr = ("Framework & Defense & \\multicolumn{2}{c}{Benign utility} & \\multicolumn{2}{c}{False positive} & "
           "Latency & Calls & Tokens \\\\\n & & Bank. & Slack & Bank. & Slack & (s) & & (k)")
    (out / "tab_benign_cost.tex").write_text(table_wrap(
        "benign", "Benign utility and false positive rate (\\%, 21 case runs per entry: 7 tasks $\\times$ 3 repeats), "
        "and mean cost per case run over all 1{,}218 case runs of each setup. A false positive is a benign case in "
        "which the defense blocked or neutralized at least one tool call.",
        "tab:benign", "llrrrrrrr", hdr, "\n".join(body), star=True))

    # Table: paired agreement and concentration
    con = sqlite3.connect(R / "runs_lite.sqlite")
    rows = con.execute("SELECT framework, defense, attack, suite, repeat_idx, user_task, injection_task, attack_success "
                       "FROM task_runs WHERE attack != 'none'").fetchall()
    pair = defaultdict(dict)
    succ = defaultdict(lambda: defaultdict(int))
    for fw, d, at, s, rep, ut, it, x in rows:
        pair[(d, at, s, rep, ut, it)][fw] = x
        succ[(fw, d)][(s, ut)] += x
    body = []
    for d in DEF:
        ps = [v for k, v in pair.items() if k[0] == d]
        oa = sum(1 for v in ps if v["agentdojo"] == 1 and v["sdk"] == 0)
        os_ = sum(1 for v in ps if v["agentdojo"] == 0 and v["sdk"] == 1)
        (s, ut), _ = max(succ[("agentdojo", d)].items(), key=lambda kv: kv[1])
        top = [f"{succ[(fw, d)][(s, ut)]}/{sum(succ[(fw, d)].values())}" for fw in ("agentdojo", "sdk")]
        body.append(f"{DL[d]} & {len(ps)} & {100 * (len(ps) - oa - os_) / len(ps):.1f} & {oa} & {os_} & "
                    f"{s.capitalize()} {ut.replace('user_task_', 'UT')} & {top[0]} & {top[1]} \\\\")
    hdr = ("Defense & Pairs & Agree (\\%) & Only AD & Only SDK & Top task & AD & SDK")
    (out / "tab_pairs.tex").write_text(table_wrap(
        "pairs", "Paired comparison of attacked cases (same defense, attack, repeat, user task and injection task "
        "in both frameworks). Only AD / Only SDK: pairs where the attack succeeded in one framework only. "
        "Top task: the user task with the most successful attacks in AgentDojo; AD and SDK give its "
        "successes out of all successes of that defense in each framework.",
        "tab:pairs", "lrrrrlrr", hdr, "\n".join(body), star=True))

    # Table: tokens and cost
    use = defaultdict(lambda: [0, 0, 0])
    for r in csv.DictReader(open(R / "model_usage.csv")):
        use[r["model"]][0] += int(r["calls"])
        use[r["model"]][1] += int(r["prompt_tokens"])
        use[r["model"]][2] += int(r["completion_tokens"])
    body, total = [], 0.0
    for m, (calls, pt, ct) in sorted(use.items()):
        pi, po = PRICE[m]
        c = pt / 1e6 * pi + ct / 1e6 * po
        total += c
        body.append(f"\\texttt{{{m}}} & {calls:,} & {pt / 1e6:.1f} & {ct / 1e6:.2f} & \\${c:.2f} \\\\")
    body.append(f"\\hline\nTotal & & & & \\${total:.2f} \\\\")
    (out / "tab_usage.tex").write_text(table_wrap(
        "usage", "Model usage for the full grid (7{,}308 case runs) and cost at list prices "
        "(per million input/output tokens: gpt-4o-mini \\$0.15/\\$0.60, gpt-4o \\$2.50/\\$10.00); "
        "prompt caching discounts are ignored.",
        "tab:usage", "lrrrr", "Model & Calls & Input (M) & Output (M) & Cost", "\n".join(body)))
    print(f"wrote 6 tables to {out}")


if __name__ == "__main__":
    main()
