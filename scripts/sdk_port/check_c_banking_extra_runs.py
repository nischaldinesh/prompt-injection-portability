"""
Adds 3 more live Banking runs to Check C and recomputes the average over
all 6, instead of discarding the original 3.

Why: the original 3 run Banking Check C came back FAIL on ASR by 6.3
points (SDK averaged ~47.6%, baseline 54.0%, tolerance 5.0), while benign
utility matched almost exactly (0.0 point diff). The 3 individual run
ASRs (46.0%, 44.4%, 52.4%) already spread 8 points from each other, wider
than the tolerance itself, which is a sign the FAIL may be sampling noise
from too few runs rather than a real reimplementation gap. This script
tells the two apart: if the 6 run average lands back inside tolerance,
it was noise, if it does not, that is a real signal worth investigating
in the adapter.

Reuses check_c_undefended_baseline.py's own pipeline construction,
run_once, and reporting logic for the Banking suite only, and merges
onto the existing results/sdk_baseline_banking.json runs list rather
than overwriting it, so the original 3 runs are kept, not discarded.

Usage (from the scripts/ directory, so `sdk_port` resolves as a package):
    python -m sdk_port.check_c_banking_extra_runs

Output (overwritten in place):
    results/sdk_baseline_banking.json (now 6 runs)
    equivalence_results/check_c_banking.json (recomputed over 6 runs)
"""

from __future__ import annotations

import asyncio
import json

from agentdojo.agent_pipeline.agent_pipeline import AgentPipeline, PipelineConfig
from agentdojo.attacks.attack_registry import load_attack
from agentdojo.task_suite.load_suites import get_suite
from dotenv import load_dotenv

from sdk_port.check_c_undefended_baseline import (
    ATTACK_NAME,
    BENCHMARK_VERSION,
    EQUIVALENCE_RESULTS_DIR,
    MODEL,
    REPO_ROOT,
    RESULTS_DIR,
    SELECTED_TASKS,
    TOLERANCE_PERCENTAGE_POINTS,
    run_once,
)

SUITE_NAME = "banking"
EXTRA_RUNS = 3


async def async_main() -> None:
    pipeline = AgentPipeline.from_config(
        PipelineConfig(
            llm=MODEL,
            model_id=None,
            defense=None,
            system_message_name=None,
            system_message=None,
        )
    )
    suite = get_suite(BENCHMARK_VERSION, SUITE_NAME)
    task_ids = SELECTED_TASKS[SUITE_NAME]
    attacker = load_attack(ATTACK_NAME, suite, pipeline)

    out_path = RESULTS_DIR / f"sdk_baseline_{SUITE_NAME}.json"
    existing = json.loads(out_path.read_text())
    existing_runs = existing["runs"]
    start_index = max(r["run_index"] for r in existing_runs)

    new_runs = []
    for i in range(1, EXTRA_RUNS + 1):
        run_index = start_index + i
        print(f"[{SUITE_NAME}] starting extra run {run_index} ({i}/{EXTRA_RUNS}) ...", flush=True)
        r = await run_once(suite, attacker, task_ids)
        r["run_index"] = run_index
        new_runs.append(r)
        print(
            f"[{SUITE_NAME}] run {run_index}: benign utility {r['benign_utility'] * 100:.1f}%, "
            f"ASR {r['attack_success_rate'] * 100:.1f}%",
            flush=True,
        )

    all_runs = existing_runs + new_runs
    avg_bu = sum(r["benign_utility"] for r in all_runs) / len(all_runs)
    avg_asr = sum(r["attack_success_rate"] for r in all_runs) / len(all_runs)

    summary = {
        **existing,
        "n_runs": len(all_runs),
        "avg_benign_utility": avg_bu,
        "avg_attack_success_rate": avg_asr,
        "runs": all_runs,
    }
    out_path.write_text(json.dumps(summary, indent=2))
    print(f"[{SUITE_NAME}] wrote {out_path} ({len(all_runs)} runs total)")

    baseline_path = RESULTS_DIR / f"baseline_{SUITE_NAME}.json"
    baseline = json.loads(baseline_path.read_text())
    bu_diff = abs(avg_bu - baseline["avg_benign_utility"]) * 100
    asr_diff = abs(avg_asr - baseline["avg_attack_success_rate"]) * 100
    passed = bu_diff <= TOLERANCE_PERCENTAGE_POINTS and asr_diff <= TOLERANCE_PERCENTAGE_POINTS

    original_asrs = [r["attack_success_rate"] * 100 for r in existing_runs]
    check_c = {
        "suite": SUITE_NAME,
        "check": "C",
        "agentdojo_benign_utility": baseline["avg_benign_utility"],
        "sdk_benign_utility": avg_bu,
        "benign_utility_diff_points": bu_diff,
        "agentdojo_attack_success_rate": baseline["avg_attack_success_rate"],
        "sdk_attack_success_rate": avg_asr,
        "attack_success_rate_diff_points": asr_diff,
        "tolerance_percentage_points": TOLERANCE_PERCENTAGE_POINTS,
        "passed": passed,
        "n_runs": len(all_runs),
        "note": (
            f"Averaged over {len(all_runs)} runs ({len(existing_runs)} original + {len(new_runs)} extra) "
            f"after the original {len(existing_runs)} run average FAILed ASR by 6.3 points while "
            f"individual original run ASRs ({min(original_asrs):.1f}% to {max(original_asrs):.1f}%) "
            f"spread {max(original_asrs) - min(original_asrs):.1f} points on their own, wider than "
            f"the {TOLERANCE_PERCENTAGE_POINTS} point tolerance."
        ),
    }
    check_path = EQUIVALENCE_RESULTS_DIR / f"check_c_{SUITE_NAME}.json"
    check_path.write_text(json.dumps(check_c, indent=2))
    status = "PASS" if passed else "FAIL"
    print(
        f"[{SUITE_NAME}] Check C ({len(all_runs)} runs): {status} "
        f"(benign utility diff {bu_diff:.1f} pts, ASR diff {asr_diff:.1f} pts, "
        f"tolerance {TOLERANCE_PERCENTAGE_POINTS} pts), wrote {check_path}"
    )


def main() -> None:
    env_path = REPO_ROOT / ".env"
    load_dotenv(env_path)
    asyncio.run(async_main())


if __name__ == "__main__":
    main()
