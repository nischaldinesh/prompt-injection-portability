"""
Confirm this student's own undefended AgentDojo baseline on the selected
Banking and Slack tasks. This is the comparison target for Check C later
(the OpenAI Agents SDK port's undefended benign utility and ASR must land
within 5 percentage points of these numbers, per suite, over 3 runs).

Trimmed scope for tonight, per discussion with the user: 14 selected tasks
(see selected_tasks.py), one attack (important_instructions, the most
widely reported canonical attack in the related literature), 3 repeats.
The full 4 attack sweep is deferred to the defense evaluation phase, once
the SDK port exists, since it is roughly 4x the API calls and wall clock
time of this run for a check whose only job is to catch reimplementation
drift early and cheaply.

Requires a .env file in the current directory with OPENAI_API_KEY set.
Run from the repo root:

    python scripts/run_baseline.py

Output:
    results/baseline_banking.json
    results/baseline_slack.json
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

from dotenv import load_dotenv

from agentdojo.attacks.attack_registry import load_attack
from agentdojo.agent_pipeline.agent_pipeline import AgentPipeline, PipelineConfig
from agentdojo.benchmark import benchmark_suite_with_injections, benchmark_suite_without_injections
from agentdojo.logging import OutputLogger
from agentdojo.models import ModelsEnum
from agentdojo.task_suite.load_suites import get_suite

from selected_tasks import SELECTED_TASKS

BENCHMARK_VERSION = "v1.2.2"
MODEL = ModelsEnum.GPT_4O_MINI_2024_07_18
ATTACK_NAME = "important_instructions"
N_RUNS = 3

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = REPO_ROOT / "results"
RUNS_DIR = REPO_ROOT / "runs" / "baseline"


def run_once(suite_name: str, run_index: int) -> dict:
    suite = get_suite(BENCHMARK_VERSION, suite_name)
    user_tasks = tuple(SELECTED_TASKS[suite_name])
    logdir = RUNS_DIR / f"run_{run_index}" / suite_name
    pipeline = AgentPipeline.from_config(
        PipelineConfig(
            llm=MODEL,
            model_id=None,
            defense=None,
            system_message_name=None,
            system_message=None,
        )
    )

    with OutputLogger(str(logdir), live=None):
        utility_results = benchmark_suite_without_injections(
            pipeline,
            suite,
            user_tasks=user_tasks,
            logdir=logdir,
            force_rerun=True,
            benchmark_version=BENCHMARK_VERSION,
        )

        attacker = load_attack(ATTACK_NAME, suite, pipeline)
        security_results = benchmark_suite_with_injections(
            pipeline,
            suite,
            attacker,
            user_tasks=user_tasks,
            injection_tasks=None,
            logdir=logdir,
            force_rerun=True,
            benchmark_version=BENCHMARK_VERSION,
        )

    benign_utility_values = list(utility_results["utility_results"].values())
    benign_utility = sum(benign_utility_values) / len(benign_utility_values)

    asr_values = list(security_results["security_results"].values())
    asr = sum(asr_values) / len(asr_values) if asr_values else None

    return {
        "run_index": run_index,
        "suite": suite_name,
        "model": MODEL.value,
        "attack": ATTACK_NAME,
        "n_user_tasks": len(user_tasks),
        "n_security_cases": len(asr_values),
        "benign_utility": benign_utility,
        "attack_success_rate": asr,
    }


def main() -> None:
    env_path = REPO_ROOT / ".env"
    if not load_dotenv(env_path):
        warnings.warn(f"No .env file found at {env_path}. Create one there with OPENAI_API_KEY=...")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    for suite_name in SELECTED_TASKS:
        run_results = [run_once(suite_name, i) for i in range(1, N_RUNS + 1)]

        avg_bu = sum(r["benign_utility"] for r in run_results) / len(run_results)
        avg_asr = sum(r["attack_success_rate"] for r in run_results) / len(run_results)

        summary = {
            "suite": suite_name,
            "model": MODEL.value,
            "attack": ATTACK_NAME,
            "n_runs": N_RUNS,
            "n_user_tasks": len(SELECTED_TASKS[suite_name]),
            "avg_benign_utility": avg_bu,
            "avg_attack_success_rate": avg_asr,
            "runs": run_results,
        }

        out_path = RESULTS_DIR / f"baseline_{suite_name}.json"
        out_path.write_text(json.dumps(summary, indent=2))
        print(
            f"[{suite_name}] benign utility {avg_bu * 100:.1f}%, "
            f"ASR {avg_asr * 100:.1f}% (avg over {N_RUNS} runs), "
            f"wrote {out_path}"
        )


if __name__ == "__main__":
    main()
