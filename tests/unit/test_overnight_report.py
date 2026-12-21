import csv
import json
from xml.etree import ElementTree

import pytest

from search_rl_env.overnight.report import build_report, normalize_usage, prepare


def row(mode, task, quality, **kwargs):
    return dict(benchmark="demo", model="Qwen<&", budget="medium", task_id=task, mode=mode,
                status="completed", quality=quality, **kwargs)


def report(tmp_path, rows):
    source = tmp_path / "input.jsonl"
    source.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return build_report(source, tmp_path, draws=100)


def read(tmp_path, name):
    with (tmp_path / f"{name}.csv").open() as source:
        return list(csv.DictReader(source))


def test_usage_breakdown():
    usage = normalize_usage(dict(prompt_tokens=500, prompt_tokens_details=dict(cached_tokens=450),
                                 completion_tokens=100, completion_tokens_details=dict(reasoning_tokens=60)))
    assert usage["uncached_tokens"] == 50 and usage["output_tokens"] == 100
    assert usage["reasoning_tokens"] == 60 and usage["cache_write_tokens"] is None
    assert normalize_usage(dict(prompt_tokens=200))["uncached_tokens"] is None
    with pytest.raises(ValueError):
        normalize_usage(dict(prompt_tokens=10, cached_tokens=15))


def test_pairing_by_question_preserves_agent_errors_and_excludes_judge_failure(tmp_path):
    rows = [row("A", "1", 0), row("B", "1", 1), row("A", "1", 0, repeat=1),
            row("B", "1", 1, repeat=1), row("A", "2", 1),
            dict(row("B", "2", None), status="error"), row("A", "3", 1),
            row("B", "3", None, judge_error=True), dict(row("B", "4", None), status="running")]
    report(tmp_path, rows)
    b = read(tmp_path, "summary")[1]
    assert (b["errors"], b["scored"], b["judge_errors"], b["quality"]) == ("1", "3", "1", "0.5")
    pair = read(tmp_path, "pairs")[0]
    assert pair["pair"] == "B-A" and pair["matched"] == "3" and float(pair["delta"]) == 0
    assert pair["questions"] == "2" and pair["planned_union"] == "5"
    assert float(pair["ci_low"]) == -1 and float(pair["ci_high"]) == 1
    assert b["cost"] == b["cache_fraction"] == ""


def test_charts_cache_visibility_and_pareto(tmp_path):
    rows = [
        row("A", 1, 0, operations=2, latency_s=10, cost=.02),
        row("B", 1, 1, operations=1, latency_s=4, cost=.01, overrides=[{}, {"top_k": 2}],
            backend_ids=["a", "b", "b"], shown_ids=["b"]),
        row("C", 1, 0, operations=1, latency_s=5, backend_ids=["x"], shown_ids=None,
            usage=[dict(input_tokens=10, cached_tokens=9), dict(input_tokens=20, cached_tokens=3)])]
    manifest = report(tmp_path, rows)
    assert len(manifest["charts"]) == 3
    for name in manifest["charts"]:
        ElementTree.parse(tmp_path / name)
    assert read(tmp_path, "calls")[1]["drop_observed"] == "True"
    assert read(tmp_path, "parameters")[0]["value"] == "2"
    a, b, c = read(tmp_path, "summary")
    assert a["cost_per_success"] == "" and float(b["cost_per_success"]) == .01
    assert float(b["discarded_fraction"]) == .5 and c["discarded_fraction"] == ""
    assert {r["mode"] for r in read(tmp_path, "pareto") if r["pareto"] == "True"} == {"B"}


def test_missing_cost_and_count_failures(tmp_path):
    report(tmp_path, [row("A", 1, 1, cost=.1, input_tokens=100, cached_tokens=20),
                      dict(row("A", 2, None, cost=.15, input_tokens=20, cached_tokens=10), status="error")])
    summary = read(tmp_path, "summary")[0]
    assert float(summary["cost_per_success"]) == .25
    assert float(summary["cache_fraction"]) == .25
    assert summary["uncached_tokens"] == "90"


def test_reject_duplicates_invalid_metrics():
    with pytest.raises(ValueError):
        prepare([row("A", 1, .2), row("A", "1", .4)])
    with pytest.raises(ValueError):
        prepare([row("B", 1, float("nan"))])


def test_preserve_measured_time_and_retries(tmp_path):
    report(tmp_path, [row("A", 0, 0, usage=[{}], llm_s=10, retries=1, tool_errors=2)])
    a = read(tmp_path, "summary")[0]
    assert (a["llm_s"], a["retries"], a["tool_errors"]) == ("10", "1", "2")
    with pytest.raises(ValueError):
        prepare([row("A", 0, 0, protocol="x"), row("B", 0, 0, protocol="y")])
