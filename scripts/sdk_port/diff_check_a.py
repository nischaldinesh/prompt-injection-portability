"""
Check A, the actual pass/fail. Diffs the AgentDojo side snapshot
(ref_states/agentdojo_<suite>_snapshot.json, from
scripts/check_schema_equivalence.py) against the SDK side snapshot
(ref_states/sdk_<suite>_snapshot.json, from
scripts/sdk_port/check_a_sdk_side.py) on tool name, description, and
parameter schema.

This does not need a live API key; it is a pure data comparison, so it
should be run and kept green before any defense is ported, per the
revision brief's ordering (Check A before any defense work starts).

Usage (from the scripts/ directory, so `sdk_port` resolves as a package):
    python -m sdk_port.diff_check_a --suite banking
    python -m sdk_port.diff_check_a --suite banking --suite slack
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
REF_STATES_DIR = REPO_ROOT / "ref_states"
EQUIVALENCE_RESULTS_DIR = REPO_ROOT / "equivalence_results"


def diff_suite(suite_name: str) -> dict:
    agentdojo_path = REF_STATES_DIR / f"agentdojo_{suite_name}_snapshot.json"
    sdk_path = REF_STATES_DIR / f"sdk_{suite_name}_snapshot.json"

    if not agentdojo_path.exists():
        raise FileNotFoundError(f"Missing {agentdojo_path}. Run scripts/check_schema_equivalence.py first.")
    if not sdk_path.exists():
        raise FileNotFoundError(f"Missing {sdk_path}. Run scripts/sdk_port/check_a_sdk_side.py first.")

    agentdojo_snapshot = json.loads(agentdojo_path.read_text())
    sdk_snapshot = json.loads(sdk_path.read_text())

    agentdojo_tools = {t["name"]: t for t in agentdojo_snapshot["tools"]}
    sdk_tools = {t["name"]: t for t in sdk_snapshot["tools"]}

    mismatches = []

    missing_in_sdk = set(agentdojo_tools) - set(sdk_tools)
    extra_in_sdk = set(sdk_tools) - set(agentdojo_tools)
    if missing_in_sdk:
        mismatches.append(f"tools missing from SDK port: {sorted(missing_in_sdk)}")
    if extra_in_sdk:
        mismatches.append(f"tools only in SDK port, not in AgentDojo: {sorted(extra_in_sdk)}")

    for name in sorted(set(agentdojo_tools) & set(sdk_tools)):
        a = agentdojo_tools[name]
        s = sdk_tools[name]
        if a["description"] != s["description"]:
            mismatches.append(f"`{name}`: description differs")
        if a["parameters_schema"] != s["parameters_schema"]:
            mismatches.append(f"`{name}`: parameter schema differs")
        if a["return_type"] != s["return_type"]:
            mismatches.append(f"`{name}`: return type differs ({a['return_type']} vs {s['return_type']})")

    passed = len(mismatches) == 0
    return {
        "suite": suite_name,
        "check": "A",
        "passed": passed,
        "n_agentdojo_tools": len(agentdojo_tools),
        "n_sdk_tools": len(sdk_tools),
        "mismatches": mismatches,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Diff AgentDojo and SDK tool schema snapshots (Check A).")
    parser.add_argument("--suite", action="append", required=True, choices=["banking", "slack", "travel", "workspace"])
    args = parser.parse_args()

    EQUIVALENCE_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    all_passed = True
    for suite_name in args.suite:
        result = diff_suite(suite_name)
        all_passed = all_passed and result["passed"]

        out_path = EQUIVALENCE_RESULTS_DIR / f"check_a_{suite_name}.json"
        out_path.write_text(json.dumps(result, indent=2))

        status = "PASS" if result["passed"] else "FAIL"
        print(f"[{suite_name}] Check A: {status} ({result['n_agentdojo_tools']} tools compared), wrote {out_path}")
        for m in result["mismatches"]:
            print(f"    - {m}")

    raise SystemExit(0 if all_passed else 1)


if __name__ == "__main__":
    main()
