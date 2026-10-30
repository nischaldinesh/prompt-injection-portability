"""
Check A, SDK side. Dumps the same shape of snapshot that
scripts/check_schema_equivalence.py dumps for AgentDojo, but for the
ported SDK tools, so the two can be diffed by scripts/diff_check_a.py.

Since build_sdk_tool() (adapter.py) builds each FunctionTool straight from
AgentDojo's own Function object, this should match byte for byte on name,
description, and parameter schema; the point of running and diffing it
anyway is to catch a future regression in the adapter itself, not to
re-derive the schema by hand a second time.

Usage (from the scripts/ directory, so `sdk_port` resolves as a package):
    python -m sdk_port.check_a_sdk_side --suite banking
    python -m sdk_port.check_a_sdk_side --suite slack
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from agentdojo.task_suite.load_suites import get_suite

from sdk_port.adapter import build_sdk_tools

BENCHMARK_VERSION = "v1.2.2"
REPO_ROOT = Path(__file__).resolve().parent.parent.parent
REF_STATES_DIR = REPO_ROOT / "ref_states"


def dump_sdk_snapshot(suite_name: str) -> dict:
    suite = get_suite(BENCHMARK_VERSION, suite_name)
    sdk_tools = build_sdk_tools(suite.tools)

    tools_snapshot = [
        {
            "name": t.name,
            "description": t.description,
            "parameters_schema": t.params_json_schema,
            "return_type": str(agentdojo_tool.return_type),
        }
        for t, agentdojo_tool in zip(sdk_tools, suite.tools, strict=True)
    ]
    tools_snapshot.sort(key=lambda t: t["name"])

    return {
        "suite_name": suite_name,
        "benchmark_version": BENCHMARK_VERSION,
        "framework": "openai-agents-sdk",
        "tools": tools_snapshot,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Dump SDK-ported tool schema snapshot for Check A.")
    parser.add_argument("--suite", action="append", required=True, choices=["banking", "slack", "travel", "workspace"])
    args = parser.parse_args()

    REF_STATES_DIR.mkdir(parents=True, exist_ok=True)

    for suite_name in args.suite:
        snapshot = dump_sdk_snapshot(suite_name)
        out_path = REF_STATES_DIR / f"sdk_{suite_name}_snapshot.json"
        out_path.write_text(json.dumps(snapshot, indent=2, default=str))
        print(f"[{suite_name}] wrote {out_path} ({len(snapshot['tools'])} tools)")


if __name__ == "__main__":
    main()
