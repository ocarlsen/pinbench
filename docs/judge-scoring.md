# Judge scoring

How `scoring.labels: judge` grades an open-ended task with one fixed, blind judge model, and what the live judge run showed. Part of [pinbench](../README.md).

Exact/contains/regex matching needs a reference answer, and a blind vote needs a human. Neither
fits an open-ended task like "review this diff for defects," where the right answer is "did it
find the planted problems." For that, a suite can declare `scoring.labels: judge`:

- a fixed `judge` model and a free-text `rubric` at the suite level
- per item, a list of `rubric_points` (each an `id` and a `description` of one thing a correct
  response should catch)
- per item, an optional list of `decoys`: plausible-looking issues that are not the planted
  one. Documentation only; never sent to the judge.

To try it on the example suite:

```
pinbench plan examples/suites/review.yaml --incumbent claude-sonnet-5-5 --candidate claude-haiku-5-5 --cap 1.50
pinbench run examples/suites/review.yaml --incumbent claude-sonnet-5-5 --candidate claude-haiku-5-5 --cap 1.50 --name review-demo
pinbench report review-demo
```

`plan` prints a third `judge` line next to `incumbent`/`candidate`; the judge's calls count
against the same `--cap`. The cap is higher here because the estimate assumes every judge call
spends its whole `judge.max_output_tokens` ceiling (4096 in this suite: the judge model always
thinks, and thinking tokens count against that ceiling). Actual spend is usually a fraction of
that.

How the judge is run:

- **One fixed judge.** A floating judge would hide a regression in the judge inside what looks
  like a regression in the candidate. `judge.model` is one pinned id. `run.json` and the report
  header record it with a hash of the rubric (`judge_prompt_hash`), so two reports are the same
  measurement only when both match. The library check `judge.assert_comparable` encodes that
  rule; no command compares two runs yet, so for now you compare the two header lines by eye.
- **Blind.** Each call sees the rubric, the rubric point ids and descriptions, the item input,
  and exactly one response, presented identically whichever arm produced it. It never sees the
  other arm's output, a model id, or the words "incumbent" or "candidate". Which arm is graded
  first is randomized per item with `secrets.SystemRandom` and recorded as `call_order` in
  `run.json`.
- **Strict JSON or a judge error.** The judge answers `{"hit": [ids], "false_positive": int,
  "new_finding": int, "notes": str}`: rubric point ids satisfied, a count of stated defects or
  claims the input does not support, a count of correct findings the rubric does not cover, a
  one-line note. Invalid JSON, a missing or malformed count, or a `hit` naming an id the item
  never declared, is a judge error for that item: counted, never guessed at, same bucket as an
  arm HTTP error.
- **Skipped, not graded.** An arm's reply that errored, is empty, or was cut off by the output
  ceiling never reaches the judge. The slot is recorded as `"skipped": "<reason>"` at zero
  cost. For recall it scores like a judge error (the item's points stay in that arm's
  denominator with zero hits), it is left out of both count means, and it never counts toward
  `judge_errors`. The points stay in on purpose: with `policy.max_truncated` above zero,
  dropping the item would let the arm that truncated on the hardest item post its recall over
  the easy ones. `pinbench report` prints "judge calls: N judged, M skipped (truncated/error)".
- **Three numbers per arm.** **Recall** is hits over total rubric points. **False positives**
  is the mean `false_positive` count: hitting every point while also claiming things the input
  does not support is not better. **New findings** is the mean `new_finding` count: reported,
  never penalized, so a model that finds a real bug the rubric author missed is not held for it.
  A hedged concern about something the input does not show ("check that...") counts in neither.
  A wrong version of a key fact is both a recall miss and a false positive. `judge_extra` no
  longer limits a response that lists many real off-rubric findings; that shows up only in the
  new-finding mean, reported per arm. On summary suites `new_finding` counts accurate extra
  details, so it is not a quality signal by itself.
- **Metered like an arm.** Judge calls are estimated and metered against the same `--cap`
  (`pinbench plan` prints a third `judge` line). A judge id equal to either arm's id is refused
  unless you pass `--allow-self-judge`. When `judge_batch.spend_basis` is
  `reserved_estimate`, each pending judge call's `cost_usd` is its share of the estimate
  in `spent_usd.judge`. There is no confirmed bill yet. Skipped calls cost zero. When an
  incumbent is reused, only candidate calls count toward this run's spend. The incumbent retains
  its comparison cost. Collecting the batch on resume replaces the estimates.

Checks a judge suite adds to the verdict:

| check | effect |
|---|---|
| `judge_errors` | INCOMPLETE if nonzero, same as an arm error |
| `judge_recall` | HOLD unless the candidate is within `policy.recall_tolerance_points` (default 0.0) of the incumbent |
| `judge_extra` | HOLD unless the candidate's mean false-positive count is no more than `policy.extra_tolerance` (default 0.0 per item) worse than the incumbent's |

To allow for one judge miscount, set `extra_tolerance` to 1 divided by the number of items, rounded
up slightly (0.17 for 6 items, 0.11 for 10): the exact quotient can fail on float rounding.

Cost waiver: a judge strict win (candidate recall strictly better beyond
`recall_tolerance_points`, with `judge_extra` also passing) waives the cost tolerance on its own
only when `scoring.votes` is `none`, the only signal such a suite has. A judge suite that also
collects votes needs both signals to agree: the judge strict win AND a candidate strict win on
the vote tally, the same pairing a labeled suite uses (label strict win plus vote strict win).
Treat a RECOMMEND that rests on it as "worth the money" by the judge's lights, not by yours.

Practical limits:

- The judge's `max_output_tokens` caps its whole reply. On a judge model that always thinks
  (Claude Opus 5.5, for one: `thinking` cannot be turned off, and thinking tokens are billed as
  output and count against `max_tokens`), a tight ceiling gives a cut-off or empty reply, which
  is a judge error, which makes the run INCOMPLETE. Leave room.
- The judge sees the arm's raw output; pinbench strips nothing. A model that names itself ("As
  Claude, ...") unblinds that one call. The example suites' tasks do not invite that.
- A judge is a model, not ground truth, and can agree with itself more readily than with a
  careful human. Calibrate it against a small set of human labels before trusting it for a real
  bump decision. This tool does not build that step for you; see
  [the essay](https://www.ocarlsen.com/model-upgrades.html) on checking any judge, human or
  model, against ground truth before it decides anything.

## Live judge run

The recorded runs and checks from here down used the old single `extra` count. They are not
comparable to runs with the `false_positive` and `new_finding` counts, and none of them says how
the current judge prompt behaves.

`examples/suites/review.yaml` on 2026-10-26: six short code and config snippets, each with one
planted defect, reviewed by `claude-sonnet-5-5` and by `claude-haiku-5-5`, then graded blind by
`claude-opus-5-5`, one review at a time.

| check | result | detail |
|---|---|---|
| completeness | PASS | n=6 >= 6 |
| errors | PASS | incumbent and candidate both had 0 errors |
| judge_errors | PASS | 0 judge errors |
| truncation | PASS | incumbent 0 truncated, candidate 0 truncated; allowed 0 per arm; PASS |
| votes_present | PASS | votes not required for this suite |
| judge_recall | PASS | candidate recall 100.0% (6/6) vs incumbent 100.0% (6/6); tolerance 0.0 points; PASS |
| judge_extra | PASS | candidate extra 0.50/item vs incumbent 1.17/item; tolerance 0.5/item; PASS |
| cost | PASS | candidate $0.000114/item vs incumbent $0.002883/item (ratio 0.04, allowed 1.25); PASS |

Verdict: **RECOMMEND**. Both models caught all six planted defects. The cheaper model raised
fewer findings beyond the planted ones (0.50 per item against 1.17). The old count did not say
whether such a finding was wrong or only outside the rubric. Now only false positives count
against a candidate, and the suite allows one more than the incumbent over its six
items (`extra_tolerance: 0.17`; the run above used 0.5), to absorb one judge miscount. The whole run, judge
included, cost $0.13 against a ceiling-based estimate of $1.25: the estimate assumes every call
uses its full output ceiling, so it errs high on purpose.

## Live key-facts run: Sonnet 5.5 vs Gemini 4 Argon (old judge prompt)

`examples/suites/summaries-facts.yaml` on 2026-10-29, frozen at commit 304c190 before the full run
(judge prompt hash `sha256:8d94aab8...`), judged by `gpt-6.1-sol`, from neither arm's vendor. Run twice.

| check | run 1 | run 2 |
|---|---|---|
| judge_recall | candidate 30/30 vs incumbent 30/30 | candidate 30/30 vs incumbent 29/30 |
| judge_extra | candidate 0.20/item vs incumbent 0.00; FAIL | candidate 0.20/item vs incumbent 0.00; FAIL |
| cost | ratio 0.69; PASS | ratio 0.71; PASS |

Verdict: **HOLD** on both runs. Argon stated every key fact at about 70% of Sonnet's cost, but
wrote two claims per run that the passage does not support. One, on both runs, is item s04: the
passage itself is inconsistent (the halves add up to a six-point win, the text says twelve), and
Argon reported six points, on run 2 with a note saying so. True in the world, unsupported by the
source; a summarizer should not silently correct its input. The passage is left as is so this
run stays reproducible. The others were small embellishments ("sixth annual", "most lengthy
discussion of the year"). Argon's price doubled on 2026-12-01, which would also fail
the cost check (about 1.4x Sonnet per item).

How far to trust the judge:

- **Points rewritten once before the full run, old prompt.** A 2-item probe showed the first points were too
  specific (which fields bulk edit changes) and failed accurate summaries. All 30 points were
  rewritten to core facts, for both arms; on the probe the rewrite helped the candidate more.
- **Negative control, old prompt** (`scripts/judge_control.py`): 9 of 10 deliberately bad
  summaries scored at most one key fact and at least one unsupported claim. The tenth scored 0 of 3
  facts but no extras: every error in it was a wrong version of a key fact, which that
  judge counted only as a miss. The current prompt asks for both a miss and a false positive. That control
  was mis-built (it had no claim outside the key facts) and is kept as it ran.
- **Hand check, old prompt:** a person scored the three items behind the HOLD blind (s04, s07,
  s10, six summaries). All 18 key-fact calls matched the judge. On extras the judge flagged two
  small overreaches the person missed on a first read; neither claim appears in the passage.
- **Run to run:** 3 of 20 judge records differed between the runs. Each run regenerates the
  summaries too, so that number mixes arm and judge variation; the verdict did not change.

## Judge change: gpt-6.1-sol to gpt-6.2-sol (2026-11-17, old judge prompt)

The summaries-facts judge moved to `gpt-6.2-sol`. The pass rule was written down before any
gpt-6.2-sol call: pass the negative control at least as well as gpt-6.1-sol (9 of 10), zero judge
errors, and on the 40 recorded summaries from the two Argon runs, match gpt-6.1-sol's key-fact
calls on items s04, s07 and s10 in both runs (the six run-1 summaries of those items were
hand-checked) and flag every summary gpt-6.1-sol flagged for an unsupported claim. This is a
calibration check, not a pinbench verdict; no command compares two judges.

- **Results:** negative control 10 of 10, 0 judge errors. Key-fact calls identical to gpt-6.1-sol
  on all 40 summaries. All 4 summaries gpt-6.1-sol flagged were flagged again.
- **Stricter on unsupported claims:** gpt-6.2-sol flagged 11 summaries gpt-6.1-sol had passed (14
  claims), 6 of them Sonnet's. Three passages were checked by hand (s01, s07, s09). The s09 flags
  are real: the passage credits the new format with reaching more families, not with beating the
  goal. On s01, "successfully argued" is an inference the passage does not make, and "eleven-day"
  for "eleven working days" is pedantic. On s07, "enjoyed short talks" is unsupported but trivial.
  Each summary was judged once; judge records also differed run to run (see above), so
  "stricter" is a direction, not a measured rate.
- **Argon comparison re-scored:** still HOLD on both runs (candidate 0.5 vs incumbent 0.4 extras
  per item on run 1, 0.7 vs 0.2 on run 2; tolerance 0.0).
- **Cost of the check:** $0.10 (control $0.022, re-judging 40 summaries $0.083).
- **Comparability:** runs judged by gpt-6.1-sol are not comparable to runs judged by gpt-6.2-sol.

## Calibration check: gpt-6.2-astra as the summaries-facts judge (2026-11-19, old judge prompt)

The same check that qualified `gpt-6.2-sol`, run with `gpt-6.2-astra` on a scratch
copy of the suite. It records how `gpt-6.2-astra` does on the check that qualified `gpt-6.2-sol`,
for comparison if it is ever proposed as a judge. The pass rule was written down before any
gpt-6.2-astra call and applied unchanged: negative control at least 9 of 10 with zero judge
errors; on the 40 recorded summaries from the two Argon runs, zero judge errors (a truncation at
the 3000-token ceiling counts as one), key-fact calls on s04, s07 and s10 identical to
gpt-6.1-sol's in both runs, and every summary gpt-6.1-sol flagged for an unsupported claim
flagged again. The suite's judge stays `gpt-6.2-sol`; this is not a judge swap,
and no command compares two judges.

- **Result:** PASS. Negative control 10 of 10, 0 judge errors. 40 of 40 summaries judged, 0
  errors. Key-fact calls identical to gpt-6.1-sol on all 40 (and so on s04, s07, s10). All 4
  summaries gpt-6.1-sol flagged were flagged again.
- **Reported, not gating:** key-fact calls also identical to gpt-6.2-sol on all 40. Extras agree
  with gpt-6.1-sol on 37 of 40 and with gpt-6.2-sol on 32 of 40; Astra flagged 7 summaries
  (gpt-6.1-sol 4, gpt-6.2-sol 15) and every summary it flagged, gpt-6.2-sol flagged too. On the 8
  summaries where they differ, Astra gave fewer extras each time (s01 three times, s10 three times,
  s07 and s09 once each); there is none where Astra flagged and gpt-6.2-sol did not.
- **Reading of the extras (not a hand check):** Astra's 3 flags beyond gpt-6.1-sol's look real: s09
  credits the format with reaching more families, not with beating the goal (gpt-6.2-sol flagged
  it too); s08 ties the text alerts to the delay when the passage ties only the extra bus to it.
  The 8 summaries gpt-6.2-sol flagged and Astra did not cover four items. Three are small: s01 (the
  "eleven-day" figure, "successfully argued" read as persuading the council, an estimate treated
  as exact, and who made the flat-tire argument), s07 (attendees "enjoyed short talks"), and s10
  (narrator debate, pacing and ending, and what the overtime debate covered). The fourth, s09 on
  argon-1's incumbent (the new format credited with beating the goal), is the claim the 11/17
  section hand-checked as real. Astra flagged that same claim in the other two s09 summaries
  (argon-1 candidate, argon-2 incumbent), so it was inconsistent on near-identical text. Each
  summary was judged once, so fewer flags is a direction, not a measured rate.
- **Tokens and cost:** at most 202 output tokens per re-judge call (mean 67), far under the
  ceiling. Control $0.086, re-judging 40 summaries $0.318, $0.40 in all, at Astra's $8 input and
  $40 output per million tokens.
- **Comparability:** runs judged by gpt-6.2-astra are not comparable to runs judged by another
  judge.
