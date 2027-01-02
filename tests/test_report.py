import json

import pytest

from pinbench import blind, judge, report, suite


def _suite_path(tmp_path, n=12, labels="exact", votes="none", min_items=10):
    items = "\n".join(
        f'  - id: q{i:02d}\n    input: "Q{i}?"\n    expect: "A{i}"' for i in range(n)
    )
    expect_block = items if labels != "none" else "\n".join(
        f'  - id: q{i:02d}\n    input: "Q{i}?"' for i in range(n)
    )
    path = tmp_path / "suite.yaml"
    path.write_text(
        f"""\
version: 1
name: demo
task: "Answer briefly."
max_output_tokens: 16
scoring:
  labels: {labels}
  votes: {votes}
policy:
  min_items: {min_items}
items:
{expect_block}
"""
    )
    return path


def _run(n, suite_path, labels_match_all=True):
    items = []
    for i in range(n):
        out = f"A{i}" if labels_match_all else "WRONG"
        items.append(
            {
                "id": f"q{i:02d}",
                "expect": f"A{i}",
                "incumbent": {"output": f"A{i}", "input_tokens": 10, "output_tokens": 2, "cost_usd": 0.01, "latency_ms": 100, "error": None},
                "candidate": {"output": out, "input_tokens": 10, "output_tokens": 2, "cost_usd": 0.005, "latency_ms": 100, "error": None},
            }
        )
    return {
        "run_name": "r1",
        "suite": str(suite_path),
        "suite_hash": "sha256:x",
        "incumbent": "incumbent-id",
        "candidate": "candidate-id",
        "cap_usd": 1.0,
        "estimate_usd": {"incumbent": 0.1, "candidate": 0.05, "total": 0.15},
        "spent_usd": {"incumbent": 0.09, "candidate": 0.04, "total": 0.13},
        "stopped_early": False,
        "items_completed": n,
        "items_total": n,
        "items": items,
    }


def test_render_text_contains_verdict_and_rule(tmp_path):
    suite_path = _suite_path(tmp_path, n=12)
    s = suite.load(suite_path)
    run = _run(12, suite_path)
    result = report.build_verdict(run, s, None, None)
    text = report.render(run, s, result, fmt="text")
    assert "Verdict: RECOMMEND" in text
    assert "Rule:" in text


def test_render_markdown_has_table(tmp_path):
    suite_path = _suite_path(tmp_path, n=12)
    s = suite.load(suite_path)
    run = _run(12, suite_path)
    result = report.build_verdict(run, s, None, None)
    md = report.render(run, s, result, fmt="md")
    assert "| check | result | detail |" in md
    assert "## Verdict: RECOMMEND" in md


def test_render_json_is_parseable(tmp_path):
    suite_path = _suite_path(tmp_path, n=12)
    s = suite.load(suite_path)
    run = _run(12, suite_path)
    result = report.build_verdict(run, s, None, None)
    payload = json.loads(report.render(run, s, result, fmt="json"))
    assert payload["verdict"] == "RECOMMEND"
    assert payload["run_name"] == "r1"


def test_render_text_shows_config_path_and_hash_when_used(tmp_path):
    suite_path = _suite_path(tmp_path, n=12)
    s = suite.load(suite_path)
    run = _run(12, suite_path)
    run["effective_config"] = {"config_path": "/some/pinbench.yaml", "config_hash": "sha256:abc"}
    result = report.build_verdict(run, s, None, None)
    text = report.render(run, s, result, fmt="text")
    assert "Config: /some/pinbench.yaml  (sha256:abc)" in text


def test_render_markdown_shows_config_path_and_hash_when_used(tmp_path):
    suite_path = _suite_path(tmp_path, n=12)
    s = suite.load(suite_path)
    run = _run(12, suite_path)
    run["effective_config"] = {"config_path": "/some/pinbench.yaml", "config_hash": "sha256:abc"}
    result = report.build_verdict(run, s, None, None)
    md = report.render(run, s, result, fmt="md")
    assert "Config: /some/pinbench.yaml  (sha256:abc)" in md


def test_render_json_includes_config_path_and_hash(tmp_path):
    suite_path = _suite_path(tmp_path, n=12)
    s = suite.load(suite_path)
    run = _run(12, suite_path)
    run["effective_config"] = {"config_path": "/some/pinbench.yaml", "config_hash": "sha256:abc"}
    result = report.build_verdict(run, s, None, None)
    payload = json.loads(report.render(run, s, result, fmt="json"))
    assert payload["config_path"] == "/some/pinbench.yaml"
    assert payload["config_hash"] == "sha256:abc"


def test_render_text_omits_config_line_when_no_config_was_used(tmp_path):
    suite_path = _suite_path(tmp_path, n=12)
    s = suite.load(suite_path)
    run = _run(12, suite_path)  # no effective_config key at all -- a pre-config run.json
    result = report.build_verdict(run, s, None, None)
    text = report.render(run, s, result, fmt="text")
    assert "Config:" not in text


def test_votes_json_bad_item_id_refused(tmp_path):
    suite_path = _suite_path(tmp_path, n=12, votes="optional")
    s = suite.load(suite_path)
    run = _run(12, suite_path)
    mapping = blind.build_mapping(run)
    bad_votes = {"ghost-item": {"vote": "A"}}
    with pytest.raises(ValueError):
        report.build_verdict(run, s, bad_votes, mapping)


def test_votes_json_bad_vote_value_refused(tmp_path):
    suite_path = _suite_path(tmp_path, n=12, votes="optional")
    s = suite.load(suite_path)
    run = _run(12, suite_path)
    mapping = blind.build_mapping(run)
    item_id = run["items"][0]["id"]
    bad_votes = {item_id: {"vote": "C"}}
    with pytest.raises(ValueError):
        report.build_verdict(run, s, bad_votes, mapping)


def test_incomplete_when_votes_required_and_missing(tmp_path):
    suite_path = _suite_path(tmp_path, n=12, labels="none", votes="required")
    s = suite.load(suite_path)
    run = _run(12, suite_path)
    result = report.build_verdict(run, s, None, None)
    assert result.verdict == "INCOMPLETE"


def _judge_suite_path(tmp_path, n=6):
    items = "\n".join(
        f'  - id: q{i:02d}\n    input: "Q{i}?"\n    rubric_points:\n      - id: p{i}\n        description: "point {i}"'
        for i in range(n)
    )
    path = tmp_path / "judge_suite.yaml"
    path.write_text(
        f"""\
version: 1
name: review
task: "Review."
max_output_tokens: 16
scoring:
  labels: judge
policy:
  min_items: {n}
judge:
  model: judge-model
  rubric: "grade strictly"
items:
{items}
"""
    )
    return path


def _judge_run(n, suite_path):
    items = []
    for i in range(n):
        items.append(
            {
                "id": f"q{i:02d}",
                "rubric_points": [{"id": f"p{i}", "description": f"point {i}"}],
                "incumbent": {"output": "out", "cost_usd": 0.01, "latency_ms": 100, "error": None},
                "candidate": {"output": "out", "cost_usd": 0.005, "latency_ms": 100, "error": None},
                "judge": {
                    "call_order": ["incumbent", "candidate"],
                    "incumbent": {"hit": [f"p{i}"], "extra": 0, "notes": "", "error": None},
                    "candidate": {"hit": [f"p{i}"], "extra": 0, "notes": "", "error": None},
                },
            }
        )
    return {
        "run_name": "jr1",
        "suite": str(suite_path),
        "suite_hash": "sha256:x",
        "incumbent": "incumbent-id",
        "candidate": "candidate-id",
        "judge_model": "judge-model",
        "judge_prompt_hash": judge.prompt_hash("grade strictly"),
        "cap_usd": 1.0,
        "estimate_usd": {"incumbent": 0.1, "candidate": 0.05, "judge": 0.2, "total": 0.35},
        "spent_usd": {"incumbent": 0.09, "candidate": 0.04, "judge": 0.18, "total": 0.31},
        "stopped_early": False,
        "items_completed": n,
        "items_total": n,
        "items": items,
    }


def test_judge_report_text_header_shows_model_and_prompt_hash(tmp_path):
    suite_path = _judge_suite_path(tmp_path)
    s = suite.load(suite_path)
    run = _judge_run(6, suite_path)
    result = report.build_verdict(run, s, None, None)
    text = report.render(run, s, result, fmt="text")
    assert "Judge: judge-model" in text
    assert run["judge_prompt_hash"] in text
    assert "judge_recall" in text
    assert result.verdict == "RECOMMEND"


def test_judge_report_markdown_header_shows_model_and_prompt_hash(tmp_path):
    suite_path = _judge_suite_path(tmp_path)
    s = suite.load(suite_path)
    run = _judge_run(6, suite_path)
    result = report.build_verdict(run, s, None, None)
    md = report.render(run, s, result, fmt="md")
    assert "Judge: `judge-model`" in md
    assert run["judge_prompt_hash"] in md


def test_judge_report_json_includes_judge_fields(tmp_path):
    suite_path = _judge_suite_path(tmp_path)
    s = suite.load(suite_path)
    run = _judge_run(6, suite_path)
    result = report.build_verdict(run, s, None, None)
    payload = json.loads(report.render(run, s, result, fmt="json"))
    assert payload["judge_model"] == "judge-model"
    assert payload["judge_prompt_hash"] == run["judge_prompt_hash"]


def test_judge_report_markdown_omits_judge_notes_when_all_match_with_zero_extras(tmp_path):
    suite_path = _judge_suite_path(tmp_path)
    s = suite.load(suite_path)
    run = _judge_run(6, suite_path)
    result = report.build_verdict(run, s, None, None)
    md = report.render(run, s, result, fmt="md")
    assert "## Judge notes" not in md


def test_judge_report_markdown_shows_judge_notes_for_diffs_and_extras(tmp_path):
    suite_path = _judge_suite_path(tmp_path, n=3)
    s = suite.load(suite_path)
    run = _judge_run(3, suite_path)
    # q00: arms differ on hits
    run["items"][0]["judge"]["candidate"]["hit"] = []
    run["items"][0]["judge"]["candidate"]["notes"] = "missed main point"
    # q01: identical hits, both arms have extra > 0 (must still be shown)
    run["items"][1]["judge"]["incumbent"]["extra"] = 1
    run["items"][1]["judge"]["incumbent"]["notes"] = "claimed | sixth\nannual"
    run["items"][1]["judge"]["candidate"]["extra"] = 1
    run["items"][1]["judge"]["candidate"]["notes"] = "added unsupported date"
    # q02: identical hits, 0 extras (must NOT be shown)

    result = report.build_verdict(run, s, None, None)
    md = report.render(run, s, result, fmt="md")

    assert "## Judge notes" in md
    assert "| item | arm | missed | extra | note |" in md
    assert "| q00 | incumbent |  | 0 |  |" in md
    assert "| q00 | candidate | p0 | 0 | missed main point |" in md
    assert "| q01 | incumbent |  | 1 | claimed \\| sixth annual |" in md
    assert "| q01 | candidate |  | 1 | added unsupported date |" in md
    assert "| q02 |" not in md


def test_judge_report_markdown_shows_judge_notes_for_skipped_or_errored_arms(tmp_path):
    suite_path = _judge_suite_path(tmp_path, n=2)
    s = suite.load(suite_path)
    run = _judge_run(2, suite_path)
    # q00: both arms have empty hits and 0 extras, but candidate was skipped
    run["items"][0]["judge"]["incumbent"] = {"hit": [], "extra": 0, "notes": "", "error": None}
    run["items"][0]["judge"]["candidate"] = {"skipped": "skipped: arm error", "hit": [], "extra": 0}
    # q01: both arms have empty hits and 0 extras, but incumbent has a judge error
    run["items"][1]["judge"]["incumbent"] = {"hit": [], "extra": 0, "notes": "", "error": "timeout"}
    run["items"][1]["judge"]["candidate"] = {"hit": [], "extra": 0, "notes": "", "error": None}

    result = report.build_verdict(run, s, None, None)
    md = report.render(run, s, result, fmt="md")

    assert "## Judge notes" in md
    assert "| q00 | candidate |  |  | skipped: arm error |" in md
    assert "| q01 | incumbent |  |  | error: timeout |" in md


def test_judge_report_incomplete_on_judge_error(tmp_path):
    suite_path = _judge_suite_path(tmp_path)
    s = suite.load(suite_path)
    run = _judge_run(6, suite_path)
    run["items"][0]["judge"]["candidate"]["error"] = "malformed judge JSON: boom"
    result = report.build_verdict(run, s, None, None)
    assert result.verdict == "INCOMPLETE"
    text = report.render(run, s, result, fmt="text")
    assert "judge_errors" in text


def test_assert_comparable_refuses_across_different_judge_runs(tmp_path):
    suite_path = _judge_suite_path(tmp_path)
    run_a = _judge_run(6, suite_path)
    run_b = _judge_run(6, suite_path)
    run_b["judge_model"] = "a-different-judge"
    with pytest.raises(judge.JudgeMismatch):
        judge.assert_comparable(run_a, run_b)


def _split_judge_run(n, suite_path):
    run = _judge_run(n, suite_path)
    for item in run["items"]:
        for arm, fp, new in (("incumbent", 0, 2), ("candidate", 0, 1)):
            record = item["judge"][arm]
            del record["extra"]
            record.update(false_positive=fp, new_finding=new)
    return run


def _rendered(tmp_path, run_fn):
    suite_path = _judge_suite_path(tmp_path)
    s = suite.load(suite_path)
    run = run_fn(6, suite_path)
    result = report.build_verdict(run, s, None, None)
    return {fmt: report.render(run, s, result, fmt=fmt) for fmt in ("text", "md", "json")}


def test_split_judge_report_shows_new_findings(tmp_path):
    out = _rendered(tmp_path, _split_judge_run)
    line = "new findings (reported, not scored): incumbent 2.00/item, candidate 1.00/item"
    assert line in out["text"] and f"- {line}" in out["md"]
    assert "not comparable" not in out["text"] + out["md"]
    payload = json.loads(out["json"])
    assert payload["judge_count_format"] == "split"
    assert payload["judge_false_positive_mean"] == {"incumbent": 0.0, "candidate": 0.0}
    assert payload["judge_new_finding_mean"] == {"incumbent": 2.0, "candidate": 1.0}


def test_split_judge_report_says_na_for_an_arm_with_nothing_scored(tmp_path):
    def run_fn(n, suite_path):
        run = _split_judge_run(n, suite_path)
        for item in run["items"]:
            item["judge"]["candidate"].update(false_positive=None, new_finding=None, skipped="skipped: arm error")
        return run

    out = _rendered(tmp_path, run_fn)
    assert "incumbent 2.00/item, candidate n/a" in out["text"]
    assert json.loads(out["json"])["judge_new_finding_mean"]["candidate"] is None


def test_legacy_judge_report_warns_it_is_not_comparable(tmp_path):
    out = _rendered(tmp_path, _judge_run)
    for fmt in ("text", "md"):
        assert 'recorded with the old single "extra" count' in out[fmt]
        assert "not comparable to runs with the split counts" in out[fmt]
        assert "new findings (reported" not in out[fmt]
    payload = json.loads(out["json"])
    assert payload["judge_count_format"] == "legacy"
    assert payload["judge_false_positive_mean"] == {"incumbent": None, "candidate": None}
    assert payload["judge_new_finding_mean"] == {"incumbent": None, "candidate": None}


def test_split_judge_report_markdown_omits_judge_notes_when_all_match_with_zero_counts(tmp_path):
    suite_path = _judge_suite_path(tmp_path)
    s = suite.load(suite_path)
    run = _split_judge_run(6, suite_path)
    for item in run["items"]:
        for arm in ("incumbent", "candidate"):
            item["judge"][arm]["false_positive"] = 0
            item["judge"][arm]["new_finding"] = 0
    result = report.build_verdict(run, s, None, None)
    md = report.render(run, s, result, fmt="md")
    assert "## Judge notes" not in md


def test_split_judge_report_markdown_shows_both_counts_for_diffs_and_nonzero(tmp_path):
    suite_path = _judge_suite_path(tmp_path, n=4)
    s = suite.load(suite_path)
    run = _split_judge_run(4, suite_path)
    for item in run["items"]:
        for arm in ("incumbent", "candidate"):
            item["judge"][arm]["false_positive"] = 0
            item["judge"][arm]["new_finding"] = 0
    # q00: arms differ on hits, both counts 0
    run["items"][0]["judge"]["candidate"]["hit"] = []
    run["items"][0]["judge"]["candidate"]["notes"] = "missed main point"
    # q01: identical hits, both arms have false_positive > 0
    run["items"][1]["judge"]["incumbent"]["false_positive"] = 1
    run["items"][1]["judge"]["incumbent"]["notes"] = "hallucinated | bug\nline2"
    run["items"][1]["judge"]["candidate"]["false_positive"] = 1
    run["items"][1]["judge"]["candidate"]["notes"] = "unsupported claim"
    # q02: identical hits, candidate has new_finding > 0 (arms differ on new_finding)
    run["items"][2]["judge"]["candidate"]["new_finding"] = 2
    run["items"][2]["judge"]["candidate"]["notes"] = "found two extra real bugs"
    # q03: identical hits, both counts 0 (must NOT be shown)

    result = report.build_verdict(run, s, None, None)
    md = report.render(run, s, result, fmt="md")

    assert "## Judge notes" in md
    assert "| item | arm | missed | false_positive | new_finding | note |" in md
    assert "|---|---|---|---|---|---|" in md
    assert "| q00 | incumbent |  | 0 | 0 |  |" in md
    assert "| q00 | candidate | p0 | 0 | 0 | missed main point |" in md
    assert "| q01 | incumbent |  | 1 | 0 | hallucinated \\| bug line2 |" in md
    assert "| q01 | candidate |  | 1 | 0 | unsupported claim |" in md
    assert "| q02 | incumbent |  | 0 | 0 |  |" in md
    assert "| q02 | candidate |  | 0 | 2 | found two extra real bugs |" in md
    assert "| q03 |" not in md


def test_split_judge_report_markdown_shows_skipped_or_errored_arms(tmp_path):
    suite_path = _judge_suite_path(tmp_path, n=2)
    s = suite.load(suite_path)
    run = _split_judge_run(2, suite_path)
    run["items"][0]["judge"]["incumbent"] = {"hit": [], "false_positive": 0, "new_finding": 0, "notes": "", "error": None}
    run["items"][0]["judge"]["candidate"] = {"skipped": "skipped: arm error", "hit": [], "false_positive": None, "new_finding": None}
    run["items"][1]["judge"]["incumbent"] = {"hit": [], "false_positive": None, "new_finding": None, "notes": "", "error": "timeout"}
    run["items"][1]["judge"]["candidate"] = {"hit": [], "false_positive": 0, "new_finding": 0, "notes": "", "error": None}

    result = report.build_verdict(run, s, None, None)
    md = report.render(run, s, result, fmt="md")

    assert "## Judge notes" in md
    assert "| item | arm | missed | false_positive | new_finding | note |" in md
    assert "| q00 | candidate |  |  |  | skipped: arm error |" in md
    assert "| q01 | incumbent |  |  |  | error: timeout |" in md


def test_split_judge_report_markdown_shows_unjudged_arm(tmp_path):
    suite_path = _judge_suite_path(tmp_path, n=2)
    s = suite.load(suite_path)
    run = _split_judge_run(2, suite_path)
    # q00: incumbent judged (hit p0, zero counts), candidate absent (e.g. cost cap / quota stop)
    run["items"][0]["judge"]["incumbent"] = {
        "hit": ["p0"],
        "false_positive": 0,
        "new_finding": 0,
        "notes": "",
        "error": None,
    }
    del run["items"][0]["judge"]["candidate"]
    # q01: incumbent judged with empty hits and zero counts, candidate absent
    run["items"][1]["judge"]["incumbent"] = {
        "hit": [],
        "false_positive": 0,
        "new_finding": 0,
        "notes": "",
        "error": None,
    }
    del run["items"][1]["judge"]["candidate"]

    result = report.build_verdict(run, s, None, None)
    md = report.render(run, s, result, fmt="md")

    assert "## Judge notes" in md
    assert "| item | arm | missed | false_positive | new_finding | note |" in md
    assert "| q00 | incumbent |  | 0 | 0 |  |" in md
    assert "| q00 | candidate |  |  |  | not judged |" in md
    assert "| q01 | incumbent | p1 | 0 | 0 |  |" in md
    assert "| q01 | candidate |  |  |  | not judged |" in md
