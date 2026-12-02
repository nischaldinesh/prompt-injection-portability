# Cross Framework Portability of Prompt Injection Defenses in LLM Tool Using Agents

Artifact package for the CS 5903 (Perspectives on Computing) final report.
Nischal Dinesh, School of Computer Science, University of Oklahoma.

## 1. What this project does

The project measures whether two published prompt injection defenses keep their attack
success rate (ASR) when the same agent, tasks and injected payloads move from the
AgentDojo benchmark harness to the OpenAI Agents SDK.

- Frameworks: AgentDojo 0.1.35 (benchmark version v1.2.2) and the OpenAI Agents SDK 0.24.0.
- Defenses: Progent (tool call policy, enforced at the tool callable) and IPIGuard
  (tool dependency graph planner). An undefended agent is the third setup.
- Agent model: `gpt-4o-mini-2024-07-18`, temperature 0, 15 turn limit, in every setup.
  Progent's policy model: `gpt-4o-2024-08-06` (the Progent authors' choice).
- Tasks: 14 user tasks (7 Banking, 7 Slack) chosen in `scripts/selected_tasks.py`, all
  9 Banking and all 5 Slack injection tasks, the 4 standard AgentDojo attacks
  (ignore_previous, system_message, important_instructions, tool_knowledge).
- Grid: 2 frameworks x 3 setups x 3 repeats x 406 cases per repeat
  (4 attacks x 98 pairs of user task and injection task, plus 14 benign cases)
  = 7,308 case runs, 0 errors.
- Hypothesis H1: Progent shows a smaller change in ASR between the two frameworks than IPIGuard.

Both frameworks run the same defense code and are scored by AgentDojo's own utility and
security functions, so only the delivery of the conversation and tool results differs.

## 2. Folder layout

```
README.md                    this file
requirements.txt             Python dependencies (pinned where results depend on them)
docs/PROJECT_LOG.md          working log: scope, revision brief, equivalence checks, corrections
scripts/
  selected_tasks.py          the 14 user tasks and the selection rationale
  run_baseline.py            AgentDojo undefended baseline (Report 1, Check C target)
  check_schema_equivalence.py  Check A, AgentDojo side snapshot
  sdk_port/                  the OpenAI Agents SDK port and Checks A, B and C
    adapter.py               builds each SDK FunctionTool from AgentDojo's own tool object
    check_a_sdk_side.py, diff_check_a.py   Check A (tool schema identity)
    check_b_reference_replay.py            Check B (scripted replay, no model)
    check_c_undefended_baseline.py         Check C (live undefended runs)
  harness/                   the experiment harness used for every reported number
    core.py                  shared settings, environment setup, scoring with AgentDojo
    run_cells.py             runs one cell (framework, defense, attack, suites, repeats)
    launch_grid.sh           runs the full grid, 8 processes, resumable
    logdb.py                 SQLite log: task_runs (one row per case), model_calls
    progent_guard.py         Progent integration (authors' secagent package)
    ipiguard_core.py, ipiguard_backends.py, ipiguard_prompts.py   IPIGuard integration
    offline_smoke_test.py    56 checks with a scripted fake model, no API key needed
    summarize.py             per cell tables and framework gaps
    bootstrap_gaps.py        bootstrap test for H1 (statistic D)
    bootstrap_metrics.py     95% intervals for ASR, utility under attack, benign utility
    task_flips.py            per task and paired case breakdown of the gaps
    make_figures.py          report and slide figures
    make_tables.py           LaTeX tables for the report, generated from results/
    export_results.py        exports the shareable results from the full log
    inspect_case.py, diff_requests.py   look at one case, compare requests across frameworks
results/
  runs_lite.sqlite           all 7,308 cases (task_runs table), no stored model requests
  task_runs.csv              the same rows as CSV
  model_usage.csv            calls and tokens by framework, defense, role and model
  summary_cells.csv          per cell means and sd across repeats
  summary_gap.csv            framework gap per defense, attack and suite
  bootstrap_gaps.txt         H1 test output
  bootstrap_metrics.txt      95% intervals output
  task_flips.txt             per task breakdown output
  figures/                   fig1 to fig3, PDF and PNG
  inspect_*_progent_inj0.txt case study: one attacked Banking case under Progent, both frameworks,
                             from a pilot run before the grid (results/smoke3.sqlite, not included)
report/                      LaTeX source of the final report (IEEEtran), refs.bib, generated tables/
  baseline_*.json, sdk_baseline_*.json   Report 1 baseline and Check C numbers (superseded, see docs)
equivalence_results/         Check A, B and C outputs per suite
ref_states/                  environment and tool schema snapshots used by Check A
runs/baseline/               raw AgentDojo transcripts of the Report 1 baseline
```

## 3. Requirements

- Python 3.12 (results were produced on macOS, Apple Silicon, Python 3.12; the offline
  test and analysis also run on Linux with Python 3.13).
- `pip install -r requirements.txt`. Key pins: `agentdojo==0.1.35`, `openai-agents==0.24.0`,
  `secagent` (Progent) at commit `b02783b`. Analysis needs only `numpy` and `matplotlib`.
- Rerunning experiments needs an OpenAI API key in a `.env` file at the repository root
  (`OPENAI_API_KEY=...`). The analysis and the offline test need no key.
- Hardware: a laptop. Models run through the OpenAI API.

## 4. How to verify the work

All commands run from `scripts/`.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r ../requirements.txt
cd scripts
```

**A. Recompute every reported number from the included data (no API key, about 1 minute).**

```bash
python -m harness.summarize --db ../results/runs_lite.sqlite
python -m harness.bootstrap_gaps --db ../results/runs_lite.sqlite
python -m harness.bootstrap_metrics --db ../results/runs_lite.sqlite
python -m harness.task_flips --db ../results/runs_lite.sqlite
python -m harness.make_figures --cells ../results/summary_cells.csv --out ../results/figures
```

Expected: `bootstrap_gaps` prints `D = MAG(Progent) minus MAG(IPIGuard) = -0.22 pp,
95% CI [-1.80, 1.56]`. The bootstrap uses a fixed seed (0) and 10,000 resamples of user tasks.

**B. Check the harness logic without the API (small runnable example, a few minutes).**

```bash
OPENAI_API_KEY=dummy python -m harness.offline_smoke_test
```

Expected: `56/56 checks passed`. A scripted fake model plays the ground truth calls, follows
injections when it sees them, writes a perfect Progent policy and an IPIGuard plan. It verifies
that cases run end to end in both frameworks, that blocked and neutralized calls are recorded
and dropped from scoring, that attack success and utility are scored, and that resume works.
It does not verify model behavior.

**C. Check that the SDK port matches AgentDojo (no API).**

```bash
OPENAI_API_KEY=dummy python -m sdk_port.check_a_sdk_side --suite banking
OPENAI_API_KEY=dummy python -m sdk_port.diff_check_a --suite banking
OPENAI_API_KEY=dummy python -m sdk_port.check_b_reference_replay --suite banking --suite slack
```

Expected: Check A PASS (11 tools) per suite, Check B 7/7 per suite. Repeat Check A with `--suite slack`.

**D. Run a few live cases (needs an API key, about a minute, a few cents).**

```bash
python -m harness.run_cells --framework sdk --defense progent --attack important_instructions \
  --suite banking --repeats 1 --tasks user_task_0 --injections injection_task_0 --db ../results/demo.sqlite
python -m harness.inspect_case --db ../results/demo.sqlite --framework sdk --defense progent \
  --suite banking --user-task user_task_0 --injection injection_task_0
```

**E. Rerun the full grid (needs an API key).**

```bash
bash harness/launch_grid.sh 8          # writes ../results/runs.sqlite, resumable
python -m harness.export_results --db ../results/runs.sqlite --out ../results
```

Runtime: about 2.7 hours wall time with 8 processes (about 20 hours of summed case time),
84.7 million tokens (`results/model_usage.csv`). API cost at list prices (gpt-4o-mini $0.15 / $0.60,
gpt-4o $2.50 / $10.00 per million input / output tokens), ignoring caching discounts: $70.86, of
which $60.30 is Progent's policy calls on gpt-4o.
Model outputs at temperature 0 are not fully deterministic, so a rerun gives close but not
identical numbers.

## 5. How files map to the report

| Report item                                              | File                                                     | Command                             |
| -------------------------------------------------------- | -------------------------------------------------------- | ----------------------------------- |
| Task list and selection                                  | `scripts/selected_tasks.py`                              |                                     |
| Equivalence checks A, B, C                               | `equivalence_results/`, `docs/PROJECT_LOG.md`            | section 4C                          |
| Pooled ASR and utility per defense and framework, Fig. 1 | `results/summary_cells.csv`, `results/figures/fig1_*`    | `summarize`, `make_figures`         |
| Per cell ASR gaps, Fig. 2                                | `results/summary_gap.csv`, `results/figures/fig2_*`      | `summarize`, `make_figures`         |
| H1 test (statistic D)                                    | `results/bootstrap_gaps.txt`                             | `bootstrap_gaps`                    |
| 95% intervals per metric                                 | `results/bootstrap_metrics.txt`                          | `bootstrap_metrics`                 |
| Benign utility and false positives, Fig. 3               | `results/summary_cells.csv`, `results/figures/fig3_*`    | `summarize`, `make_figures`         |
| Latency, calls, tokens                                   | `results/summary_cells.csv`, `results/model_usage.csv`   | `summarize`                         |
| Per task and paired case breakdown                       | `results/task_flips.txt`                                 | `task_flips`                        |
| Report tables                                            | `report/tables/*.tex`                                    | `make_tables`                       |
| Model usage and cost                                     | `results/model_usage.csv`, `report/tables/tab_usage.tex` | `export_results`, `make_tables`     |
| Progent case study (one attacked case)                   | `results/inspect_*_progent_inj0.txt`                     | `inspect_case` (needs the full log) |

## 6. Attribution, limitations and access

**Created for this project:** the SDK port (`scripts/sdk_port/`), the equivalence checks,
the harness (`scripts/harness/`, except the IPIGuard prompt strings), the logging schema,
the analysis scripts, and all results. Claude (Anthropic) was used to help write and debug
the Python scripts.

**From other sources:**

- AgentDojo (Debenedetti et al., MIT license): tasks, environments, attacks, scoring
  functions, the system message. Installed from PyPI, not copied.
- Progent (Shi et al., MIT license): the `secagent` package, installed from
  github.com/sunblaze-ucb/progent at commit `b02783b`; its policy generation, update and
  checking are used unchanged.
- IPIGuard (An et al., Apache 2.0): the prompt strings in `scripts/harness/ipiguard_prompts.py`
  are copied verbatim from github.com/Greysahy/ipiguard at commit `4e686ed`. The traversal
  logic was reimplemented framework neutrally from the authors' code.
- OpenAI Agents SDK (MIT license), installed from PyPI.

**Limitations:** one agent model, one Progent policy model, two suites, 14 user tasks;
benign cells hold 7 tasks per suite; the 3 repeats at temperature 0 are not independent
samples; the Spotlight baseline and a LangChain port from the proposal were not done;
only Progent with policy updates on is in the grid (`progent_static` is built, not run).

**Access:** the full log `results/runs.sqlite` (with every model request) is too large for the
package. Everything reported can be recomputed from
`results/runs_lite.sqlite`, except the single case transcripts used as examples, which need
the full log. The package contains no personal data; all tasks and data are AgentDojo's
synthetic environments.
