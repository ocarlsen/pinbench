"""Blind LLM-judge scoring: one fixed judge model grades one arm's output at a time.

Refuses to do: show the judge a model id, the word "incumbent"/"candidate", or both arms'
outputs in one call -- each judge call sees the rubric, the rubric_points ids and
descriptions, the item input, and exactly ONE output, presented identically regardless of
which arm produced it. Refuses to guess at a malformed judge reply: a reply that is not
strict JSON, or whose "hit" ids are not a subset of this item's rubric_points, is a judge
error for that item, counted, never silently dropped or partially parsed. Refuses to let
two reports with different judge ids or different rubric text be compared as if they were
the same measurement. Refuses to call the judge at all on an arm's reply that errored, is
empty, or was cut off by the output ceiling (scoring.TRUNCATION_STOP_REASONS) -- the
truncation/error check already makes that item's run INCOMPLETE, so grading the fragment
would only spend a judge call on an answer that can never count; that arm's record instead
carries "skipped": "<reason>" and cost_usd 0.0 (scoring.py scores it like a judge error in
judge_recall, zero hits over the item's points, excludes it from judge_extra_mean, and never
counts it in judge_error_count). Refuses to fill in a count the judge did not report: a reply
without both "false_positive" and "new_finding" is a judge error.
"""

from __future__ import annotations

import hashlib
import json
import secrets
from dataclasses import dataclass
from typing import Optional

from . import config as config_mod
from . import cost as cost_mod
from . import providers
from . import resume as resume_mod
from . import scoring as scoring_mod

# Fixed across every call: the only things that vary per call are the rubric (suite-level,
# folded into the prompt hash) and the single output being graded. Never mentions "incumbent"
# or "candidate", or any model name -- the judge is told only that it is grading "a response".
JUDGE_SYSTEM_PROMPT = (
    "You are a strict, blind grader. You will be given a task, an input, a rubric, a list "
    "of rubric points (each with an id and a description), and exactly one response to that "
    "input. You do not know and must not guess which system produced the response.\n\n"
    "For each rubric point, decide whether the response satisfies it. Then make two separate "
    "counts:\n"
    "- false_positive: each defect or claim the response asserts as fact that the input "
    "contradicts or cannot show (invented, wrong or distorted), including a wrong statement "
    "about something a rubric point covers.\n"
    "- new_finding: each correct, substantive finding the input supports that no rubric point "
    "covers.\n"
    "A hedged concern about something the input does not show (\"check that...\", \"if this "
    "is ever...\") counts in neither. A remark that the input comes without tests, "
    "documentation or a stated reason counts in neither, unless the input shows one; then it "
    "is a false_positive. Count no statement in both. Style nitpicks, restatements of the task "
    "or of another finding, and general advice count in neither.\n\n"
    "Reply with ONLY strict JSON, no prose before or after, in exactly this shape:\n"
    '{"hit": ["<rubric point id>", ...], "false_positive": <integer count>, '
    '"new_finding": <integer count>, "notes": "<one short sentence>"}\n'
    "\"hit\" must be a subset of the given rubric point ids. If the response satisfies none, "
    'use "hit": [].'
)


class JudgeParseError(ValueError):
    pass


class JudgeMismatch(ValueError):
    """Two runs used a different judge model or a different rubric; not comparable."""


@dataclass
class JudgeOutcome:
    hit: list
    notes: str
    # None whenever nothing was counted (errored, skipped or pending slot), never 0.
    false_positive: Optional[int] = None
    new_finding: Optional[int] = None
    error: Optional[str] = None
    # Set instead of calling the judge at all, when the arm's own reply errored, was empty,
    # or was truncated. Mutually exclusive with `error`: a skip is never also a judge error.
    skipped: Optional[str] = None


# Per-call HTTP timeout (seconds) for sync arm and judge calls; `run --timeout` overrides it.
DEFAULT_TIMEOUT_S = config_mod.BUILTIN_DEFAULTS["timeout_s"]

def prompt_hash(rubric: str) -> str:
    """sha256 of the fixed system prompt + this suite's rubric text.

    Recorded in run.json (and the report header) so a later run against the same rubric
    with the same judge id is provably the same measurement, and a run with either changed
    is provably not -- see `assert_comparable`.
    """
    payload = JUDGE_SYSTEM_PROMPT + "\n" + rubric
    return "sha256:" + hashlib.sha256(payload.encode("utf-8")).hexdigest()


def pick_call_order() -> list:
    """["incumbent", "candidate"] in a random order, recorded per item so the order in
    which the two blind calls happened is known even though the judge itself never sees
    which side is which."""
    sides = ["incumbent", "candidate"]
    secrets.SystemRandom().shuffle(sides)
    return sides


def _rubric_points_block(rubric_points) -> str:
    return "\n".join(f"- {p.id}: {p.description}" for p in rubric_points)


def build_messages(item, suite, output_text: str) -> tuple:
    """(system, user) for grading ONE output of this item. Contains no model id and no
    "incumbent"/"candidate" anywhere in the scaffold text pinbench writes."""
    system = JUDGE_SYSTEM_PROMPT + "\n\nRubric:\n" + suite.judge.rubric
    user = (
        f"Task given to the response:\n{suite.task}\n\n"
        f"Input:\n{item.input}\n\n"
        "Rubric points to check for (id: description):\n"
        f"{_rubric_points_block(item.rubric_points)}\n\n"
        f"Response to grade:\n{output_text}\n\n"
        "Return the strict JSON described in your instructions, nothing else."
    )
    return system, user


def parse_response(raw_text: Optional[str], valid_ids) -> JudgeOutcome:
    """Strict parse of the judge's reply. Any violation raises JudgeParseError; callers
    turn that into a per-item judge error, never a guessed score."""
    if not raw_text:
        raise JudgeParseError("empty judge reply")
    try:
        data = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise JudgeParseError(f"not valid JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise JudgeParseError(f"judge reply is not a JSON object: {raw_text[:200]!r}")

    hit = data.get("hit")
    if not isinstance(hit, list) or not all(isinstance(h, str) for h in hit):
        raise JudgeParseError(f"'hit' must be a list of strings, got {hit!r}")
    valid_ids = set(valid_ids)
    unknown = [h for h in hit if h not in valid_ids]
    if unknown:
        raise JudgeParseError(f"'hit' names unknown rubric point id(s): {unknown}")

    counts = {}
    for name in ("false_positive", "new_finding"):
        if name not in data:
            raise JudgeParseError(f"'{name}' is missing")
        if not scoring_mod.is_count(data[name]):
            raise JudgeParseError(f"'{name}' must be a non-negative integer, got {data[name]!r}")
        counts[name] = data[name]

    notes = data.get("notes")
    if not isinstance(notes, str):
        raise JudgeParseError(f"'notes' must be a string, got {notes!r}")

    return JudgeOutcome(hit=sorted(set(hit)), notes=notes, **counts)


def interpret_reply(reply, item, suite) -> JudgeOutcome:
    """The parsing half of `judge_output`, split out so a batch judge result (which never
    makes the call itself -- it already has a Reply from `anthropic.reply_from_batch_result`)
    can go through the exact same error/truncation/strict-parse rules as a sync judge call.

    A transport/HTTP error on the call itself is a judge error (reply.error), never a
    malformed-JSON error -- the two are kept distinct in JudgeOutcome.error's text so a
    report can tell "the judge broke" from "the judge answered badly".
    """
    if reply.error is not None:
        return JudgeOutcome(hit=[], notes="", error=reply.error)
    if reply.stop_reason in scoring_mod.TRUNCATION_STOP_REASONS:
        # A cut-off reply is never parsed, even if the fragment happens to be valid JSON:
        # the judge did not finish, so whatever it wrote is not its answer.
        err = f"judge output truncated at max_output_tokens={suite.judge.max_output_tokens} (stop_reason={reply.stop_reason!r})"
        return JudgeOutcome(hit=[], notes="", error=err)
    valid_ids = [p.id for p in item.rubric_points]
    try:
        outcome = parse_response(reply.output, valid_ids)
    except JudgeParseError as exc:
        return JudgeOutcome(hit=[], notes="", error=f"malformed judge JSON: {exc}")
    return outcome


def judge_output(judge_id, item, suite, output_text, api_key, params=None, timeout_s=DEFAULT_TIMEOUT_S):
    """Call the fixed judge model on exactly one output. Returns (JudgeOutcome, Reply)."""
    system, user = build_messages(item, suite, output_text)
    adapter = providers.route(judge_id)
    reply = adapter.call(judge_id, system, user, suite.judge.max_output_tokens, api_key, params=params, timeout=timeout_s)
    return interpret_reply(reply, item, suite), reply


def judge_request_params(judge_id, item, suite, output_text, judge_price) -> dict:
    """The batch request body for one judge call -- same messages `judge_output` would send,
    built through `anthropic.build_params` so a batch judge request and a sync judge call
    are byte-identical. Anthropic-only (batch mode refuses a non-Anthropic judge before this
    is ever called; see runner.plan's Anthropic-only check)."""
    from .providers import anthropic as anthropic_mod

    system, user = build_messages(item, suite, output_text)
    return anthropic_mod.build_params(judge_id, system, user, suite.judge.max_output_tokens, judge_price.request_defaults)


def _outcome_record(outcome: JudgeOutcome, cost_usd: Optional[float]) -> dict:
    return {
        "hit": outcome.hit,
        "false_positive": outcome.false_positive,
        "new_finding": outcome.new_finding,
        "notes": outcome.notes,
        "error": outcome.error,
        "cost_usd": cost_usd,
        "skipped": outcome.skipped,
    }


def skip_reason(reply) -> Optional[str]:
    """Why the judge must never be called on this arm's reply, or None to proceed.

    Checked BEFORE spending anything: an arm reply that errored, has no output (empty or
    None), or was cut off by the output ceiling is never sent to the judge -- grading it
    would spend a judge call on an answer that scoring.is_truncated / the error itself
    already makes this item's run INCOMPLETE over.
    """
    if reply.error is not None:
        return "skipped: arm error"
    if not reply.output:
        return "skipped: arm output empty"
    if reply.stop_reason in scoring_mod.TRUNCATION_STOP_REASONS:
        return "skipped: arm output truncated"
    return None


def run_judge_stage(meter, judge_id, judge_price, api_key, suite, item, arm_replies: dict, timeout_s=DEFAULT_TIMEOUT_S, only_arms=None, sleep_fn=None, stop=None) -> tuple:
    """Judge both arms' outputs for one item, blind and in a random call order.

    `arm_replies` is {"incumbent": providers.Reply, "candidate": providers.Reply}; both
    must be present (the caller only invokes this once both arms were attempted). An arm
    whose reply trips `skip_reason` is never sent to the judge: its record carries
    "skipped": "<reason>", cost_usd 0.0, and no meter check/charge happens for it at all.
    Returns (record, stopped_early): `record` has "call_order" plus whichever of
    "incumbent"/"candidate" were judged or skipped before the cap stopped it -- a partial
    record is still returned, never discarded, same as a partial run.
    """
    order = pick_call_order()
    if only_arms is not None:
        # run --reuse-incumbent: the incumbent's judge record is carried over, not re-made.
        order = [arm for arm in order if arm in only_arms]
    record = {"call_order": order}
    for arm in order:
        reply = arm_replies[arm]
        reason = skip_reason(reply)
        if reason is not None:
            outcome = JudgeOutcome(hit=[], notes="", error=None, skipped=reason)
            record[arm] = _outcome_record(outcome, 0.0)
            continue
        est = cost_mod.estimate_judge_call_cost(suite, item, judge_price)
        if not meter.check(est):
            return record, True
        # The judge model's own request_defaults (prices.yaml) travel with it, same as an
        # arm's do: a judge that needs a model-specific thinking/effort shape gets it.
        box = {}

        def _once():
            box["outcome"], judge_reply = judge_output(judge_id, item, suite, reply.output, api_key, params=judge_price.request_defaults, timeout_s=timeout_s)
            return judge_reply

        # A 429 / quota error is retried with bounded backoff; the failed attempts' billed
        # tokens (if any) are charged here, so a retry never hides spend.
        judge_reply, prior_cost = resume_mod.call_with_rate_limit_retry(_once, judge_price, est, sleep_fn, meter=meter, stop=stop)
        outcome = box["outcome"]
        cost_usd = prior_cost + meter.charge(cost_mod.actual_call_cost(judge_reply, judge_price, est), est)
        record[arm] = _outcome_record(outcome, cost_usd)
        if resume_mod.is_rate_limited(judge_reply):
            raise resume_mod.RateLimitExhausted(f"judge call rate limited after retries: {judge_reply.error}", record)
    return record, False


def assert_comparable(run_a: dict, run_b: dict) -> None:
    """Refuse to treat two runs as the same measurement unless they used the same judge
    model AND the same rubric (judge_prompt_hash covers the rubric text). Different judge
    ids or different rubrics are different instruments; their recall and count numbers are not
    on the same scale and must never be diffed against each other.
    """
    a_model, b_model = run_a.get("judge_model"), run_b.get("judge_model")
    a_hash, b_hash = run_a.get("judge_prompt_hash"), run_b.get("judge_prompt_hash")
    if a_model is None or b_model is None:
        raise JudgeMismatch("one or both runs have no judge_model recorded; not judge-scored runs")
    if a_model != b_model:
        raise JudgeMismatch(f"different judge models: {a_model!r} vs {b_model!r}")
    if a_hash != b_hash:
        raise JudgeMismatch(f"different judge prompt hash (the rubric or pinbench's judge prompt changed): {a_hash!r} vs {b_hash!r}")
