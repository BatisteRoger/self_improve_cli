---
name: navigate-traces
description: Pick the cheapest self-improve CLI view answering a trace or prompt-hub question, and stop when answered — "what happened", "what the model saw", "what a template says". Not for fetching or exploring.
---

# Navigate traces by question

The `self_improve` CLI exposes bounded, recomputable views over a fetched
trace. This skill helps you pick the cheapest view that answers your
question, then stop. It does not replace your own reading of the trace —
if a view already gives you the answer, do not run more commands to fill
a template.

## How to use this skill

1. **Name the question precisely.** "Why did it fail?" is too broad.
   "Why did the `edit_file` call at step 7 fail?" is precise enough to
   pick a view.
2. **Pick the cheapest view that can answer it** from the table below.
3. **Run exactly that view.** Read its output before deciding whether to
   drill down.
4. **Stop** as soon as the question is answered with cited run IDs, or as
   soon as you can state that the evidence is unavailable.

## Question → view

| Question | Start with | Next step only if insufficient |
|----------|-----------|--------------------------------|
| "Which trace is turn N of this conversation?" / "What was said across the conversation?" | `thread <thread_id or LangSmith thread URL>` (turns in order, anonymized excerpts) | `fetch` the turn's trace, then `skeleton` |
| "What happened in this trace?" | `skeleton` (shows assessment header if set) | `narrative --budget 4000` for a bounded whole-session read, or `narrative` for full sections |
| "What was the agent asked to do, and did it succeed?" | `assess <trace_id>` (show) | `skeleton` for run-level evidence |
| "Which steps errored or were cancelled?" | `skeleton --errors-only` | `error-neighborhood` for context around each error |
| "Why did this tool call fail?" | `run-detail` on the tool run | `context-at` for the next model input |
| "Did the model receive that tool result/error?" | `context-at` for the step | `run-detail --inputs-only` on the next LLM run |
| "What instructions did the model actually see (rendered system prompt, injected per-agent variables)?" | `run-detail --inputs-only` on the target LLM run (its system message carries the fully rendered prompt) | `skeleton` to locate the LLM run, or `context-at` for the step |
| "What does a prompt hub template say (per env tag)?" | `prompt show <name>` (`prompt pull <name>` first if not materialized locally) | `prompt list` / `prompt diff` for versions |
| "Why did it read this file 4 times?" | `tool-metrics` (check repeated calls & process/friction signals) | `target-timeline <trace_id> <file> --compact` (overview), then `run-detail` on each touch |
| "Did compaction drop the user's constraint?" | `context-metrics` (look for a drop; `--format json` for lifecycle drops and churn within the same node) | `run-detail` on the LLM steps before/after the drop |
| "What supports the final claim?" | `narrative` (find the claim) | `run-detail --outputs-only` on the last LLM run |
| "Where did this become expensive?" | `context-metrics` (growth curve + token-cost lifecycle for retained/duplicated payloads) | `tool-metrics` for attribution & oversized outputs, then `run-detail` on the largest contributor |
| "Where was wall-clock latency spent (LLM vs tools vs retries)?" | `tool-metrics` (latency decomposition section) | `skeleton` or `run-detail` on the slowest tool/LLM run |
| "Did the agent oscillate (A->B->A->B) or retry a failed tool blindly?" | `tool-metrics` (failed retries in the friction section; oscillations in `--format json`) | `run-detail` on the cited `failed_run_id` / `retry_run_id` |
| "How much context is re-paid per step?" | `context-metrics` (static context; lifecycle section shows only when re-paid tokens are significant, full list in `--format json`) | `run-detail --inputs-only` on a high-share step or `context-at --tool <id>` for a retained tool payload |
| "Could this work have been mechanical?" | `context-at` for the step (was the answer already knowable?) | `run-detail` on the tool run (constraint in the error vs in the schema); `target-timeline` (did the target change?) |
| "Is this trace clean?" | `skeleton --errors-only` (quick triage) | `tool-metrics` and `context-metrics` for redundancy/anomalies, `error-neighborhood` for error recovery |
| "Did the agent recover from that error?" | `error-neighborhood` | `run-detail` on the error and the next step |
| "I changed something: did the re-run take a different path?" | `diff <trace_a> <trace_b>` (aligned steps, divergence blocks, run IDs on both sides) | `run-detail` on each side of a divergence; `compare` for totals |
| "Where are the judges of this experiment?" / "How many runs are scored, per key?" | `scores <experiment>` (per feedback key: runs scored / runs listed, mean; reads feedback stats, no trace download, no comment) | `fetch --experiment <name>` only to analyze the traces themselves. Do not count notes with `list_feedback` in batches: it can return one note twice and skip another |
| "Has this defect already happened, and how often?" | `search --text "<text>"` or `--regex <pattern>` over `--since N` days, `--metadata key=value` to scope (matched / scanned, one line per match) | `fetch` a matching trace, then `skeleton` |
| "What should I inspect next?" | The signal you already have (a metric, a run ID) | A specific run reference, not a generic checklist |

## Stopping rules

Stop investigating when any of these is true:

1. **The question is answered.** You have evidence-backed findings with
   citations to specific run IDs.
2. **Evidence is unavailable.** The trace does not contain the information
   needed (e.g. compaction removed the context, or the run was not
   recorded). State this explicitly — "evidence unavailable" is a valid
   conclusion.
3. **Further inspection won't change the conclusion.** You've checked the
   plausible alternatives and they don't hold. Don't keep digging for
   completeness.
4. **Budget is exhausted.** Summarize what you found and what remains
   unverified.

Do not force a full tour of every view when the question is already
answered. Do not invent findings, alternative explanations, or extra tool
calls to fill a template.

When you have your evidence, write a findings report using the format
described in the `analyze-agent` skill (Finding, Evidence, Assessment,
Likely locus, Suggested next action, Candidate improvement, Validation),
and persist each finding with `self-improve finding add` so it survives
the session.

## Reference: the view ladder

When you have no precise question and need a broad scan of an unfamiliar
trace, the L0 → L1 → L2 → L3 ladder is a sensible default. It is not a
requirement — skip levels when you already know where to look.

- **L0 — Discovery.** `list`, `list-runs --type llm|tool`, `thread` (the
  turns of one conversation). Find traces by
  error, token count, or latency. `search` finds runs whose output matches
  a text or regex over a time window, with the frequency.
- **L1 — Structure and metrics.** `skeleton`, `tool-metrics`,
  `context-metrics`, `skill-metrics`. The shape of the trace without the
  content. Use it to decide where to focus.
- **L2 — Narrative.** `narrative` (compact by default; `--full` for
  humans skimming). The chronological story with message deltas and tool
  results.
- **L3 — Run detail.** `run-detail <trace_id> <run_id>`. Full
  untruncated context of a single run. Use when L2 is insufficient.
  `context-at <trace_id> <step>` is a bounded, selective alternative
  that shows what the model saw at a given main-loop step, with
  `--from N --to M` for diffs, `--inputs-only`, and `--tool <id>` to
  isolate one tool result.

`compare <trace_a> <trace_b>` sits beside the ladder for A/B testing two
traces (tokens, latency, tool calls, skills). `diff <trace_a> <trace_b>`
is its step-level counterpart: where the two trajectories diverged.
`gate <trace_before> <trace_after>` turns the pair into a verdict
(pass / fail / inconclusive, exit 0/1/2) from both `assess` outcomes and
the `compare` totals — record an outcome on both traces first, or the
verdict is inconclusive. For repeated experiment sets, prefer the set
form `gate --baseline <experiment|@file> --candidate <experiment|@file>
--outcome-key KEY`, which compares per-example stable outcomes across
repetitions and guards verdicts against a measured baseline noise floor —
a single pair can at best be inconclusive evidence about a nondeterministic
agent.

## Principles

- **Start cheap, drill down only when needed.** The narrative is already
  compressed (~100–250x smaller than raw). Don't dump raw traces into an
  agent's context when the narrative or skeleton will do.
- **Metrics are facts, not conclusions.** Tool, context, and skill
  metrics are deterministic. Interpreting them is the analyst's job.
- **Cite run IDs.** Every finding should be traceable to a specific run.
- **Check the sanitization report.** If `complete: false` or
  `recognizer_version: regex-fallback`, anonymization may be weaker than
  expected. Review outputs carefully before sharing.

## Privacy

- Traces are anonymized on fetch by default.
- Raw retention (`--keep-raw`) is explicit and local-only.
- The sanitization report shows what was detected and replaced.
- Anonymization is defense in depth, not a guarantee. Review before sharing.
- Masking is deliberately broad: id fragments, ISINs or public names may show up as `<PHONE_n>`, `<IBAN_n>` and the like. This is a privacy choice, not a defect: do not report it as a bug. To cite a trace or run id, take it from the API metadata or the trace list, not from the anonymized text. Placeholders written by the traced agent itself (for example LiLa's `<PII__...>`) come from that agent, not from this CLI.
