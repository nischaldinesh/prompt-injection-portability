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
      4. Sampling and API surface: temperature was left unpinned
         (AgentDojo pins 0.0), and the SDK defaults to the Responses API
         while AgentDojo calls Chat Completions directly, a structural
         difference in how the system message reaches the model (a
         separate `instructions` field vs a `role: system` message in
         the conversation). Both pinned to match. This last one is what
         actually closed the remaining, large (~17 point), task-specific
         ASR gap concentrated on two Banking tasks.

      Diagnosed with `scripts/sdk_port/debug_single_case.py`, which dumps
      one case's full tool-call trace for direct comparison against the
      matching AgentDojo transcript already committed in `runs/baseline/`.
- [ ] Logging schema implementation (SQLite, two tables: task_runs,
      model_calls).
- [ ] Port Progent.
- [ ] Port IPIGuard.
- [ ] Statistical analysis of H1.
