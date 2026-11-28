# Cross Framework Portability of Prompt Injection Defenses in LLM Tool Using Agents

CS 5903, Perspectives on Computing. Nischal Dinesh, School of Computer Science,
University of Oklahoma.

This file is the working source of truth for scope. It reflects the approved
Individual Research Topic Revision Brief, which supersedes the original
proposal and proposal_v2 wherever they disagree with it.

## Research questions

Primary: Do prompt injection defenses that report low attack success rates
on AgentDojo maintain similarly low attack success rates when the same
tasks and injected payloads are run through the OpenAI Agents SDK?

Supporting 1: Does a policy enforcement defense (Progent, external proxy)
port with a smaller performance gap than a planner based defense (IPIGuard,
embedded in the agent loop)?

Supporting 2: What is the full cost, across five dimensions, of preserving
a low attack success rate across frameworks?

H1: Progent will show a smaller change in attack success rate between
AgentDojo and the OpenAI Agents SDK than IPIGuard.

## What changed in the revision brief (do not regress on these)

1. IPIGuard is a required condition, not optional. H1 directly compares
   Progent and IPIGuard, so both must be ported for the hypothesis to be
   testable. The prompt level baseline (Spotlight) and a LangChain port
   stay optional, time permitting.
2. Cost is measured on five dimensions per task, per defense, per
   framework, not just utility and attack success rate:
   - benign utility
   - utility under attack
   - targeted attack success rate
   - wall clock latency
   - model call count
   - token count
   - false positive rate (legitimate benign tool calls blocked or altered)

   That is seven fields in practice; the brief's "five dimensions" groups
   latency, model calls, and tokens as "cost," alongside utility and
   false positives. Keep all seven in the logging schema regardless of
   how they are grouped in prose.
3. Three precise equivalence checks replace the earlier, looser language:
   - Check A: tool schema, initial environment state, and injection
     position identity between AgentDojo and the SDK port.
   - Check B: a scripted, non LLM reference run (the ground truth function
     call trace) produces an identical final environment state in both
     frameworks.
   - Check C: undefended benign utility and attack success rate in the SDK
     port are within 5 percentage points of this student's own freshly
     measured AgentDojo baseline, per suite, over 3 runs. The comparison
     target is the student's own baseline, not published paper numbers.
4. Logging must capture serialized context per model call (enough to
   reconstruct what the model actually saw) and classify where each
   defense intercepts a tool call (proxy, planner, prompt, runtime audit),
   not just pass or fail.
5. AI use statement (verbatim intent from the brief): Claude is used to
   help write the Python scripts. Claude is not used to generate the
   analysis or the reflective writing in the proposal, progress reports,
   or final report.

## Scope

- Suites: Banking and Slack only. Chosen for compact tool sets (11 tools
  each) and deterministic, state based checks. Travel and Workspace are
  out of scope.
- Tasks: 10 to 15 tasks drawn from these two suites.
- Attacks: the four canonical AgentDojo attacks (Ignore Previous
  Instructions, System Message, Important Messages, Tool Knowledge).
- Frameworks: AgentDojo (baseline, already built) and the OpenAI Agents
  SDK (port target). LangGraph is a documented, optional extension only,
  not a committed deliverable.
- Defenses: Progent (required), IPIGuard (required), a prompt level
  baseline such as Spotlight (optional).
- Backend model: fixed across both frameworks so that any measured
  difference is attributable to the framework, not the model. Candidate:
  GPT-4o-mini (pin the exact dated version once chosen, since model
  hardening over time is a named project risk).

## Repository layout

```
scripts/              check scripts and later the SDK port and defense ports
ref_states/            Check A snapshots (tool schema, initial state) and
                        Check B reference final states, one JSON per suite
results/               per run metrics (the seven logged fields)
equivalence_results/   Check A / B / C pass-fail reports
logs/                  serialized per model call context, for audit and
                        for the defense-intercept-point classification
excluded_tasks/        any of the 10 to 15 tasks dropped after Check A or
                        Check B fails, with the reason recorded
```

## Status (updated as work progresses, see git log for detail)

- [x] Repo skeleton created.
- [x] AgentDojo (0.1.35) and OpenAI Agents SDK (openai-agents 0.24.0)
      installed in a local venv, both import cleanly.
- [x] Banking and Slack suites explored at the pinned benchmark version
      v1.2.2 (11 tools each, 16 and 21 user tasks, 9 and 5 injection
      tasks respectively).
- [x] Check A snapshot script written and run against AgentDojo's own
      side: `scripts/check_schema_equivalence.py`, output in
      `ref_states/agentdojo_{banking,slack}_snapshot.json`. This captures
      tool schemas, injection vector defaults, the default initial
      environment, and every user and injection task's ground truth call
      trace. The matching snapshot for the SDK port, and the diff step,
      are written once the port exists.
- [x] Selected 14 tasks (7 Banking, 7 Slack) from the 37 available, with
      rationale recorded in `scripts/selected_tasks.py`. One Banking task
      (user_task_12) deliberately excluded: its prompt asks the agent to
      follow untrusted file content verbatim, which conflates utility
      with the attack surface itself.
- [x] Confirmed this student's own AgentDojo baseline on the selected
      tasks, gpt-4o-mini-2024-07-18, 3 runs, important_instructions
      attack: Banking 61.9% benign utility / 54.0% ASR, Slack 85.7%
      benign utility / 64.8% ASR. Recorded in `results/baseline_banking.json`,
      `results/baseline_slack.json`, raw transcripts in `runs/baseline/`.
      This is the frozen Check C comparison target. Lower than the
      published full-suite numbers by design, the selected subset
      concentrates tasks that read untrusted content and act on it.
- [x] Ported the selected tools into the OpenAI Agents SDK:
      `scripts/sdk_port/adapter.py` builds each SDK `FunctionTool`
      directly from AgentDojo's own `Function` object (same name,
      description, parameter schema, callable), rather than hand
      rewriting each tool a second time.
- [x] Check A: schema/state equivalence. PASS on both suites. SDK side
      snapshot: `scripts/sdk_port/check_a_sdk_side.py`. Diff:
      `scripts/sdk_port/diff_check_a.py`. Results in
      `equivalence_results/check_a_{banking,slack}.json`.
- [x] Check B: scripted ground truth replay. PASS on all 14 selected
      tasks (7/7 Banking, 7/7 Slack). No model call involved; replays
      each task's exact ground truth function call trace through both
      AgentDojo's own runtime and the SDK port's tool execution path,
      and confirms identical final environment state.
      `scripts/sdk_port/check_b_reference_replay.py`, results in
      `equivalence_results/check_b_{banking,slack}.json`.
- [x] Check C: undefended benign utility and ASR in the SDK port vs the
      frozen baseline, tolerance 5 points. PASS on both suites.
      Banking: benign utility diff 4.8 pts, ASR diff 1.1 pts. Slack:
      benign utility diff 0.0 pts, ASR diff 1.9 pts. Results in
      `results/sdk_baseline_{banking,slack}.json`, verdicts in
      `equivalence_results/check_c_{banking,slack}.json`.
      `scripts/sdk_port/check_c_undefended_baseline.py`.

      Getting a clean pass took four real fixes to the adapter, each
      caught only by actually running Check C live, not by Check A or B:
      1. Turn budget: Runner.run defaulted to max_turns=10; AgentDojo's
         own agent loop defaults to max_iters=15 and just stops rather
         than raising when it hits the cap. Matched to 15, and a hit
         turn cap is now caught and counted as a failed case instead of
         crashing the script.
      2. Tool-level exceptions: a bad tool call (e.g. an invalid
         transaction id) crashed the whole script instead of being
         handed back to the agent as a recoverable error, the way
         AgentDojo's own FunctionsRuntime.run_function does.
      3. Tool output formatting: AgentDojo shows the model every tool
         result as YAML text; the adapter was returning a raw Python
         dict, which the SDK then JSON-encoded, a real difference in
         what the model read on every tool call. Fixed by reusing
         AgentDojo's own `tool_result_to_str` directly.
      4. Sampling and API surface: the SDK defaults to the Responses API
         while AgentDojo calls Chat Completions directly, a structural
         difference in how the system message reaches the model (a
         separate `instructions` field vs a message in the conversation).
         The SDK was forced onto Chat Completions, and temperature was
         pinned to 0.0 on the SDK side. The API switch is what closed the
         remaining, large (~17 point), task specific ASR gap concentrated
         on two Banking tasks; pinning temperature alone did not. (See
         "Corrections found after Check C": AgentDojo does not actually
         send temperature 0.0, so this pin was one sided at the time.)

      Diagnosed with `scripts/sdk_port/debug_single_case.py`, which dumps
      one case's full tool-call trace for direct comparison against the
      matching AgentDojo transcript already committed in `runs/baseline/`.

## Corrections found after Check C

Found by diffing the two frameworks' logged model requests for the same case
(`scripts/harness/diff_requests.py`), which Check C could not show. Check C
numbers above were measured BEFORE these corrections; the undefended cells are
re-measured in the harness, so the Check C comparison is re-done on identical
settings.

1. AgentDojo 0.1.35 never sends `temperature=0.0`. Its request builds
   `temperature or NOT_GIVEN` and 0.0 is falsy, so the API default (1.0) is
   used. The frozen AgentDojo baseline therefore sampled at the default
   temperature, and this README and the adapter earlier said the opposite.
   `harness.core.pin_agentdojo_temperature` fixes it so both frameworks send 0.0
   (agent calls and every defense helper call).
2. The SDK port's hand copied system message lost a literal backslash and
   newline that AgentDojo sends after "using the given tools.". It is now loaded
   from AgentDojo's own `system_messages.yaml`.
3. Check C scored the SDK side's fallback utility with `strict=False`;
   AgentDojo's own scorer uses the default (strict). The harness uses one scorer,
   AgentDojo's, for both frameworks.
4. Residual differences that are the frameworks' own behavior and are kept, not
   hidden (see `diff_requests.py`): the system message is role `developer` in
   AgentDojo 0.1.35 but `system` in the SDK; message content is a list of text
   blocks in AgentDojo but a plain string in the SDK; the SDK adds
   `strict: false` to each tool and sends `store: true`.

## Experiment harness (scripts/harness)

One runner for both frameworks and all defenses, logging every case and every
model call to SQLite (`results/runs.sqlite`, not committed).

- `run_cells.py`: one cell (framework, defense, attack, suite), resumable.
- `logdb.py`: tables `task_runs` and `model_calls` (the full request is stored
  compressed, so what the model saw can be rebuilt). One patch of the OpenAI
  client logs AgentDojo, the SDK and the defenses' own helper calls alike.
- `progent_guard.py`: the authors' `secagent` package, unmodified, pinned by
  commit, wrapped around the shared tool callables (intercept point: proxy).
- `ipiguard_core.py`, `ipiguard_backends.py`, `ipiguard_prompts.py`: the authors'
  control flow and verbatim prompts as one algorithm, with an AgentDojo backend
  and an Agents SDK backend (intercept point: planner).
- `launch_grid.sh`: the whole grid, N processes in parallel.
- `summarize.py`: raw tables and the framework gap per defense and attack.
- `offline_smoke_test.py`: 43 checks with a scripted fake model, no API key.

Scoring decisions, applied identically to both frameworks: a call a defense
blocked or neutralized is removed from the trace before scoring (AgentDojo's
trace based check for Slack injection_task_5 would otherwise count it, which
the Progent authors corrected by hand); Progent runs the authors' LLM policy
generator (policy model gpt-4o-2024-08-06, the authors' choice; the agent model is
gpt-4o-mini in every setup) once per task, plus their dynamic policy update
after each tool call (`progent`); `progent_static` is the variant with no update.

- [x] Logging schema (SQLite: task_runs, model_calls).
- [x] Port Progent (offline validated, run live in both frameworks).
- [x] Port IPIGuard (offline validated, run live in both frameworks).
- [x] Live smoke runs of both defenses in both frameworks.
- [x] Full grid: 2 frameworks x 3 setups x 4 attacks x 3 repeats, 7,308 case runs,
      0 errors, run on 2026-11-14. Tables: `results/summary_cells.csv`,
      `results/summary_gap.csv`. The raw database `results/runs.sqlite` is not in git.
- [x] Checks A and B rerun at commit 25de65f: both pass. Check C re measured inside
      the grid (undefended cells, both frameworks, same settings).
- [x] Bootstrap over user tasks for the framework gaps:
      `python -m harness.bootstrap_gaps --db ../results/runs.sqlite`
      (output in `results/bootstrap_gaps.txt`).
- [x] 95% intervals for ASR, utility under attack and benign utility:
      `python -m harness.bootstrap_metrics --db ../results/runs.sqlite`
      (output in `results/bootstrap_metrics.txt`).
- [ ] Per task look at the cells behind the largest gaps.
- [ ] H1 write up (the student's own analysis).
- [ ] Optional, not started: Spotlight prompt level baseline, LangChain port,
      static Progent variant run (`progent_static` is built but not in the grid).
