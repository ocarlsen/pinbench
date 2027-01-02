# Changelog

## Unreleased

`plan` and `run` read the per-call timeout from the suite's `timeout_s`, then
`pinbench.yaml`, then fall back to 60 seconds. `--timeout` overrides all three.
`plan` prints the effective timeout. Both commands flag an explicit `--timeout`
with `--batch` as ignored. `scripts/judge_control.py` accepts `--config` and uses
the same timeout, judge and prices defaults as `run`.

`report.md` now includes a `## Judge notes` table built solely from `run.json`
for judge-scored runs, listing each item where the arms differ on hits or
counts, where either arm has a non-zero count, or where either arm was skipped
or errored (columns: item, arm, missed point ids, `false_positive` and
`new_finding` on split runs or `extra` on legacy runs, and judge note).

The judge's single `extra` count is split in two. The judge prompt asked for real findings
missing from the rubric, yet `judge_extra` held a candidate for having more of them. The judge
now returns `false_positive` (stated defects or claims the input does not support), which feeds
`judge_extra`, and `new_finding` (correct, but not on the rubric), which is reported and never
penalized. `extra_tolerance` now limits false positives only. A reply without both counts is a
judge error.

- `review.yaml` sets `extra_tolerance` to 0.17 (was 0.5): one more false positive than the
  incumbent over its six items, to absorb one judge miscount. The old allowance was larger because
  the old count included real findings.
- The built-in `extra_tolerance` default is now 0.0 (was 0.5), so new runs of a judge suite that
  sets no tolerance are held more often: one more false positive than the incumbent is a HOLD. To
  allow for a judge miscount, set it in the suite or `pinbench.yaml`; a value already set there
  still applies. Recorded runs that saved their effective policy keep their verdict. A judged run
  with no `effective_config` in its `run.json` is re-reported with the new default unless its suite
  sets one.
- The judge prompt hash changes, so judge runs from before and after are not comparable.
- Old runs still report with their recorded count, and with their verdict except as noted above.
- An unfinished old judge run, including one with a submitted judge batch, cannot be resumed
  after upgrading, so finish it first.
- Old judged runs cannot be an incumbent source for `--reuse-incumbent`.
- Custom rubrics that talk about "extra" findings must be reworded, because the judge no longer
  returns that field.
- Two example suite files changed (`review.yaml` and `summaries-facts.yaml`), so
  `pinbench bump` refuses a `verdict.json` written before this change for those suites until
  `pinbench report` is run again.

An optional `retired` mapping in the prices file records active redirects with
their target, effective date and source. Planning refuses a retired pin before
spending and names the replacement. A retired id cannot also have a price row.

Simultaneous starts and stale lock takeovers now claim one writer per run name.
A resume re-reads its checkpoint under the lock. A refused first batch create
no longer leaves an empty run directory behind.

New `--batch` and `--batch-judge` runs prefix request ids with a per-run `run_nonce`.
Collection rejects a mismatched poll id, unexpected or duplicate result ids, and empty
results. Existing judge batches keep their original ids on resume.

A fresh `run` checks for `run.json` and `batch.json` again after taking the run lock,
so it refuses a name claimed while it was planning. An uncertain first `--batch` create
still protects the name, even without an id. A local network guard or a known refusal
such as HTTP 401 now releases it. Timeout and interrupt messages distinguish starting
over from collecting a judge batch with `--resume`.

`run --reuse-incumbent` now refuses a `--batch-judge` source whose judge batch did not finish
(`judge_batch.status` other than `ended` or `nothing_to_judge`, such as `timed_out` or `poll_failed`).
Such a run is not marked `stopped_early`, so it was accepted with only a carried-errors warning: its
incumbent slots read "not judged" and their judge `cost_usd` was a reserved-estimate placeholder,
which the reuse then rescaled and recorded as an ordinary cost. Resuming the source collects its
batch, and the finished run can then be reused. A source whose batch ended with judge errors is
still accepted with the warning.

`run --batch-judge`: when the judge batch's spend is a reserved estimate (`judge_batch.spend_basis`
`reserved_estimate`: the batch timed out, polling or fetching results failed after submit, or the
submit outcome is unknown), each pending judge call's `cost_usd` in `run.json` is now that call's
own estimate. Before, every such call recorded 0.0 while `spent_usd.judge` held the whole reserve,
so the per-call costs did not add up to the recorded judge spend. The report's `judge: batched`
line now ends with ", judge spend is a reserved estimate" for such a run. `spent_usd.judge` is
unchanged, as are skipped calls and a reused incumbent's judge records; a batch that was never
created (`submit_failed`, `not_submitted_cap`) still records 0.0 throughout. Collecting the batch
with `run --resume` replaces the estimates with the actual costs. See docs/judge-scoring.md.

`examples/prices.yaml`: `gemini-4-argon` is retired. Google redirects it to `gemini-4-carbon` from
2026-12-15 (Google AI Studio deprecation notice, "Gemini 4 Argon redirects to Gemini 4 Carbon
Dec 15"), so a run pinned to Argon would measure Carbon under Argon's name. A run that names it now
refuses for lack of a price row. Recorded Argon runs (2026-10-29) are unchanged; they were priced
at the introductory $2.00 / $10.00 per 1M tokens, half the standard-tier $4.00 / $20.00 that
the row carried from 2026-12-01 (Google's pricing page).

The summaries-facts judge moves from `gpt-6.1-sol` to `gpt-6.2-sol` (price row added); rubric,
points and policy are unchanged. A check against a pass rule written before the first gpt-6.2-sol
call (negative control 10 of 10, key-fact calls identical on 40 recorded summaries) passed, and
runs judged before the change are not comparable to runs after it; see docs/judge-scoring.md.

A `gpt-6.2-astra` price row is added, with a calibration check as the summaries-facts judge
against a pass rule written before the first Astra call (negative control 10 of 10, 0 errors,
key-fact calls identical to gpt-6.1-sol on 40 recorded summaries, $0.40) that passed; the suite's
judge stays `gpt-6.2-sol`; see docs/judge-scoring.md.

`run --resume` may now drop `--hold-judge-on-errors` (adding it stays refused). A held run whose candidate
item errors every time could never submit its judge batch through the CLI: resuming with the flag
held it again and resuming without it was refused. Dropping it re-runs the errored arms once, then
submits the batch for the arms that did not error (errored arms recorded as skipped, final stop
`arm_errors_judged`), records the release (`run_modes.hold_judge_on_errors` false, `hold_released_at`
in the resume history), and the report says the batch was released with N arm error(s)
still present. The held-run stop message now names this escape.

`run` survives a crash or an exhausted quota, and can be resumed. A sync run now writes `run.json`
after every item (atomic, `status: in_progress`), so a kill at hour 5 keeps every finished item;
before, it wrote once at the end. SIGTERM, SIGHUP and SIGINT let the call in flight return, persist
and exit 143, 129 or 130 (a second signal abandons the call). `run` refuses a `--name` whose
`run.json` exists (it silently overwrote it) unless `--resume NAME` is given; default names gain a
random suffix. An arm or sync judge call that is HTTP 429 or quota-exhausted is retried with bounded
backoff (billed tokens on failed attempts are charged), then the run stops with `stop_reason`
`quota_or_rate_limit`, prints its exact resume command and exits 6. `run --resume NAME` continues a
stopped or crashed run: it refuses unless suite, arms, request params, judge, reuse source and batch
flags match what the run recorded, keeps finished arms and reused-incumbent slots, re-runs errored
and never-attempted arms (truncated outputs are kept, not re-run), and counts spend so far against
`--cap`. A `--batch-judge` run resumes judge-only: a recorded batch id is polled and collected
(arms kept as recorded), never re-submitted; an unknown submit outcome is refused (check the
Anthropic console). A run is `complete` only when every arm succeeded or truncated; otherwise it is
`stopped` and `report` writes no `verdict.json` (an `in_progress` checkpoint exits 1). An abandoned
call is charged at its estimate, `run.lock` stops two processes sharing a run, and `run.json` is
fsynced. Exit codes 6 and 129/130/143 are new. The report header notes a resumed or in-progress run.

`run --batch-judge` / `plan --batch-judge`: run the arms synchronously, then send every judge call
as one Anthropic Message Batch at the judge row's `batch_multiplier`. A judged run with a
non-Anthropic arm (Gemini) cannot use `--batch`, which is all-or-nothing and Anthropic-only, so its
Anthropic judge paid full price; this halves just the judge. Refuses before any spend with
`--batch`, a suite with no judge, a non-Anthropic judge, or a judge row with no `batch_multiplier`.
Judge request bodies come from the same builder as a sync judge call, and arms the judge skips
(errored, empty, truncated) are recorded as skipped and not sent. The cap is checked against arms
spend plus the whole batch estimate before submitting; actual token cost is charged at the batch
price after the results arrive. The arms are written to `run.json` before the batch is submitted,
the id goes to `batch.json`, and a batch that outlasts `--max-wait` is left running with the judge
records marked "not judged" (the verdict is INCOMPLETE). `run.json` records `judge_batch`, not
`batch`, and `--reuse-incumbent` of such a run rescales the judge cost by
`judge_batch.price_multiplier` while treating its arm cost as sync-priced. Works with
`--reuse-incumbent` (only the candidate's judge calls are batched). The report header notes
`judge: batched (id ...)`.
Batch API calls (create, poll, results) retry transient failures (429, 5xx, 529, timeouts,
connection errors) with bounded exponential backoff, never other 4xx or a malformed result. A
create is retried only after a 429 (no batch was created); any other transient create failure is
an unknown outcome, never re-sent or adopted, recorded as `submit_outcome_unknown` at the
reserved estimate with exit 1 (check the Anthropic console, then `run --resume`). A judge batch that times out now exits 5 and records its
spend as the reserved estimate, not 0. The arm phase reserves the judge batch's estimate under
the cap, so the arms stop early instead of stranding the judging.

The cost meter no longer under-charges an errored reply that carries billed tokens (issue #20,
follow-up to the Gemini continuation change). `cost.actual_call_cost` now takes the call's
estimate and, for an errored reply with both token counts, charges the tokens at price for an
HTTP 4xx or a reply with a stop reason (a complete response, such as an empty-text truncation,
whose usage is exact), and the higher of tokens and the estimate for any other error (5xx,
timeout, dropped connection), where the last hop's outcome is unknown. A reply missing
either count is unchanged: a 4xx is $0 and any other error is the estimate. A Gemini
continuation reply with no continuation_token now keeps an unreported output count as None
instead of 0.

Gemini adapter follows `status: requires_continuation`. A non-streaming hop stops at 32,768
tokens on gemini-4-carbon and gemini-4-argon (docs: aistudio.google.com/docs/long-decode), and a
live run at thinking_level medium came back after 32,765 thought tokens with no text, which was
recorded as an empty-output error. `call()` now resends the same request plus the response's
`continuation_token` until the status changes, joins visible text, and sums input, visible and
thought tokens across hops (every hop is billed). The loop stops at the summed
`max_output_tokens` or after `ceil(max_output_tokens / 32768) + 1` hops and records stop reason
`incomplete`, which scoring already counts as truncation. The per-call `timeout` applies per hop.
A hop that fails after earlier hops succeeded returns the error with the summed tokens. A
single-hop call is unchanged.

`run --reuse-incumbent RUN` / `plan --reuse-incumbent RUN` (issue #17): reuse a fixed incumbent's
stored outputs and judge records from an earlier judged run instead of paying for them again.
The candidate and its judge calls run as usual; `spent_usd.incumbent` is 0 and `plan` estimates
the incumbent side at $0. Refuses before any call unless RUN holds the incumbent id (in either
arm, not both), with the same suite hash, judge model and judge prompt hash (the first caller
of `judge.assert_comparable`), the same recorded request params, and a complete (not stopped
early, every item) record; `--limit` and `--batch` refuse with it. The reused arm's cost is
recomputed from recorded tokens at this run's prices (an errored or tokenless arm keeps its
recorded cost; a batch source's incumbent judge cost, which has no tokens, is rescaled by the
source's recorded batch multiplier) for the cost check and report (recorded figure kept as
`reused_cost_usd`), `run.json` records `reused_incumbent`, and the report says beside the
verdict that the two arms were judged in different sessions and counts only the judge calls
made this run. A source that is itself a reuse run refuses only when the arm being reused is its reused
incumbent slot; its freshly measured candidate can be reused. A batch source's recorded
judge multiplier must be a number > 0 and <= 1, as in `prices.load`, or the run refuses. Carried-over arm or judge errors,
and a reused arm with more truncated outputs than `policy.max_truncated`, make the verdict
INCOMPLETE; `plan` and `run` warn about them before spending. Judge errors and skips
carry over as recorded; no re-judging.

`run --timeout SECONDS` (issue #8): the per-call HTTP timeout for arms and the judge, which was
fixed at 60 seconds in every provider adapter with no way to change it. A long input on a model
that always thinks can take minutes per call, and a timeout lands as an error. Default stays
60; the value used is recorded in run.json as `timeout_s`; a non-positive value is refused
before any call. `--batch` runs are unaffected.

`run --batch` / `plan --batch`: send every Anthropic arm (and the judge, if any) as one
Anthropic Message Batch at the batch discount instead of one call per item
(`pinbench/batch.py`, `providers/anthropic.py`'s `create_batch`/`get_batch`/`fetch_results`/
`cancel_batch`). Anthropic-only -- a non-Anthropic id among incumbent/candidate/judge refuses
the whole run before anything is sent, never a half-batched mix. The discount is a new
`batch_multiplier` row in `prices.yaml` (0.5 on the three Claude rows here, "a 50 percent
discount on both input and output tokens":
https://platform.claude.com/docs/en/about-claude/pricing); a row with no `batch_multiplier`
refuses to run under `--batch` rather than guess a price. Results are mapped back to items by
`custom_id`, never by line position -- the vendor states results may come back out of order
(https://platform.claude.com/docs/en/build-with-claude/batch-processing). An errored/canceled/
expired result is an arm error costing $0, same as a 4xx on the sync path. The cost cap gates
submission only (one batch is one request; there is no per-call point left to stop mid-run);
an over-run discovered after results come back is recorded
(`run.json`'s `batch.cap_exceeded_after_results`) and warned about loudly, never prevented
after the fact since the money is already spent. `latency_ms` is `null` on every batch item
(no per-call timing exists). Default
`--max-wait` is 86400 seconds, riding to the vendor's own 24-hour expiry rather than failing
fast on a batch that is usually about to finish anyway ("most batches completing within 1
hour"). No `--resume-batch`: a batch left running past `--max-wait` or Ctrl-C keeps its ids in
the run's `batch.json`. The same `--name` is refused. With a new or automatically generated name,
the work starts over and can cost you again.

`scripts/judge_control.py` and `examples/controls/summaries-facts-controls.yaml`: a negative
control for a judge suite. One deliberately bad summary per item (one fact kept, one wrong, one
left out, one invented claim) goes through the suite's judge exactly as an arm's output would;
each must score at most `max_hits` points and at least `min_extra` unsupported claims, and any
lenient grade or judge error exits 1. Offline tests prove a lenient judge goes red.

`examples/suites/summaries-facts.yaml`: the summaries suite's passages and task, scored by a
fixed judge against three key facts per item, with unsupported claims counted as extras. For
outputs too close for a useful A/B vote. Judge `gpt-6.1-sol` (price row added), from neither
vendor of a Claude-vs-Gemini comparison. Strict tolerances (0.0 recall, 0.0 extras),
frozen before the full run; the header records the one rubric calibration after a 2-item probe.

Google Gemini provider (`pinbench/providers/gemini.py`, `GEMINI_API_KEY`, ids starting
`gemini-`), on the Interactions API (`POST /v1beta/interactions`, key in the
`x-goog-api-key` header, `store: false`). Billed output is visible plus thought tokens
(`usage.total_output_tokens + usage.total_thought_tokens`), since Google bills thinking at the
output rate. The interaction `status` is recorded lower-cased as the stop reason, and
`incomplete` joins `scoring.TRUNCATION_STOP_REASONS`; empty text is a failure, as on the other
adapters. Inside the adapter, a `generation_config` mapping in `params` merges into the
request's generation_config, so `thinking_level` never drops the output ceiling. Between a
model's `request_defaults` and a suite's `params` the merge stays per top-level key: a suite
that sets its own `generation_config` replaces the model's, `thinking_level` included. `examples/prices.yaml` gains `gemini-4-argon` at its introductory $2/$10 rate
(through 2026-11-30; $4/$20 from 2026-12-01, see the entry above) with `thinking_level: low`, the
lowest level, since Argon cannot turn thinking off.

`run` builds its per-provider key map from `providers.ENV_KEYS`. It had two providers
hard-coded, so a Gemini arm would pass the plan, bill the incumbent's first call, then crash
with `KeyError: 'gemini'`.

`watch` now checks only the providers `pins.yaml` uses. It used to iterate every adapter, so
adding a provider made `watch` exit 1 ("UNREACHABLE: ... is not set") for anyone who pins
nothing there.

Judge stage skips a bad arm output instead of grading it: an arm's reply that errored, is
empty, or was cut off by the output ceiling (`scoring.TRUNCATION_STOP_REASONS`) is never
sent to the judge (`judge.skip_reason`, `judge.run_judge_stage`). A live run had been
spending a full judge call (about $0.10) grading a truncated output the truncation check
then made the run INCOMPLETE over anyway. The skipped slot is recorded as
`"skipped": "<reason>"` with `cost_usd` 0.0. `scoring.judge_recall` scores it like a judge
error (points kept in the denominator, zero hits), `judge_extra_mean` leaves it out, and
`judge_error_count` never counts it, so a truncation tolerated by `policy.max_truncated`
cannot shrink one arm's denominator and lift its recall. `report` prints a new "judge calls: N judged, M skipped
(truncated/error)" line, and `run` prints a loud warning when every item on one arm was
skipped (`scoring.judge_arms_fully_skipped`). The pre-run cost estimate is unchanged (it is
already a ceiling); only actual judge spend drops.

Project configuration: an optional `pinbench.yaml` at the project root (found by walking up
from the current directory, or `--config PATH`) sets defaults for `cap_usd`, a `judge`
fallback block (model/max_output_tokens/rubric), `paths` (pins/prices/suites/runs, resolved
relative to the config file's own directory), and a `policy` fallback block. Precedence is
CLI flag > suite > `pinbench.yaml` > built-in default, applied the same way by one set of
resolvers (`config.py`) everywhere a setting is used; `incumbent`/`candidate` are refused as
config keys (a model comparison is chosen per run, never defaulted); a malformed file, a cap
at or below zero, or a negative policy value refuses the same way. Every `run` records its
full effective settings and provenance in `run.json`, including which config file (if any)
and its content hash, with the config file and any config-resolved path written relative to
the current directory so no absolute local path lands in `run.json` or the `report.md` that
`bump` commits; `pinbench report`'s header names the config file and hash when one was
used, and reloads the suite using the run's own recorded judge/policy fallback so a later
report is unaffected by `pinbench.yaml` changing or disappearing. New `pinbench config
[--suite SUITE]` command prints the effective settings and each one's source. The judge's
built-in default model (previously only a literal inside the example suite) now lives in
`config.BUILTIN_DEFAULTS`, overridable by `pinbench.yaml`, with the suite's own `judge:`
block still winning. New example `pinbench.yaml` at the repo root.

Judge strict-win cost waiver correction: a judge recall strict win now waives the cost
tolerance on its own only when the suite's `scoring.votes` is `none` (its only independent
signal); a suite that also collects votes needs both the judge strict win and a candidate
vote strict win to agree, matching `verdict._hold_checks`'s long-standing docstring.

Blind LLM-judge scoring (`scoring.labels: judge`): a fixed, pinned judge model grades one
arm's output at a time against a suite-level rubric and per-item rubric points, blind (no
model ids, no side labels, randomized call order recorded per item), returning strict JSON
(`hit`/`extra`/`notes`). New checks `judge_errors` (INCOMPLETE on any), `judge_recall`, and
`judge_extra` (HOLD-causing, tolerances in `policy`). Judge calls are estimated and metered
against the same `--cap` as the arms, and a suite whose judge id equals either arm's id is
refused unless `--allow-self-judge` is passed. `run.json` and the report record the judge's
model id and a hash of its rubric (`judge_prompt_hash`); `judge.assert_comparable` refuses to
treat two runs as the same measurement when either differs. New example suite
`examples/suites/review.yaml` (6 synthetic code/config snippets with planted defects).

## 0.1.0

Initial release: registry (`pins.yaml`), suite runner against Anthropic and OpenAI, a cost cap
checked before and during a run, a blind A/B voting page, a printed decision rule
(RECOMMEND / HOLD / INCOMPLETE), and a gated `bump` command that edits a pin on a branch.
