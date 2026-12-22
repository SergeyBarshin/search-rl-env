"""Замороженная панель и пары без GPU и сети."""
from pathlib import Path

import pytest

from search_rl_env.overnight import full_remote, holdout, run, three


@pytest.fixture
def frozen(tmp_path, monkeypatch):
    monkeypatch.setattr(three, "ROOT", tmp_path)
    monkeypatch.setattr(run, "DATA", tmp_path)
    monkeypatch.setattr(run, "PATHS", {"trust": (None, tmp_path)})
    monkeypatch.setattr(holdout, "TIMEOUTS", tmp_path/"timeouts.json")
    monkeypatch.setattr(three, "MANIFESTS", {"trust": tmp_path/"input.json"})
    run.write(holdout.TIMEOUTS, dict(request_timeout_s=120, episode_timeout_s=900))
    run.write(tmp_path/"input.json", {})
    run.write(tmp_path/"active", "job")
    ids = [str(i) for i in range(200)]
    run.write(tmp_path/"trust.json", dict(calibration=["c"], evaluation=ids))
    run.write(tmp_path/"reserved.json", {"trust": ids[100:]})
    run.write(tmp_path/"queries.tsv", "\n".join(f"{q}\tquestion {q}" for q in ["c", *ids]))
    report = dict(passed=True, benchmark="trust", job="job", code_sha256=three.sha(Path(full_remote.__file__)),
                  input_sha256=three.sha(three.MANIFESTS["trust"]))
    for suffix in ("", "-bm25"):
        run.write(tmp_path/"parity/job"/f"trust{suffix}.json", dict(report, arm="bm25") if suffix else report)
    monkeypatch.setattr(full_remote, "make_backend", lambda name, lexical:
                        full_remote.FullBackend(None, {"lexical": lexical}))
    return tmp_path


@pytest.mark.parametrize("bad", ["99", "c", "101", "missing", 100])
def test_holdout_rejects_overlap_duplicates_unknown_or_numeric(frozen, bad):
    ids = run.load(frozen/"reserved.json")["trust"]
    ids[0] = bad
    run.write(frozen/"reserved.json", {"trust": ids})
    with pytest.raises(ValueError):
        holdout.panel("trust")


@pytest.mark.parametrize("suffix", ["", "-bm25"])
def test_holdout_needs_both_parity_reports(frozen, suffix):
    (frozen/"parity/job"/f"trust{suffix}.json").unlink()
    with pytest.raises(ValueError):
        holdout.paired_jobs("trust", False, holdout.config())


def test_holdout_interleaved_and_frozen(frozen):
    cfg = holdout.config()
    smoke = holdout.paired_jobs("trust", True, cfg)
    assert [j[2]["task_id"] for j in smoke] == ["c", "c"]
    jobs = holdout.paired_jobs("trust", False, cfg)
    assert len(jobs) == 200
    assert [j[1]["arm"] for j in jobs[:4]] == ["held_bm25", "held_rerank", "held_rerank", "held_bm25"]
    assert [j[2]["task_id"] for j in jobs] == [str(i) for i in range(100, 200) for _ in range(2)]
    for backend, spec, row, question, _, _ in jobs:
        assert backend.manifest["lexical"] == (spec["arm"] == "held_bm25")
        assert spec["prompt"] == holdout.server_pair.START_PROMPT
        assert spec["initial_search"] and not spec["require_followup"]
        assert spec["timeout"] == 900 and spec["request_timeout_s"] == 120
        assert row["split"] == "evaluation" and row["mode"] == "B" and row["budget"] == "medium"
        assert question == "question " + row["task_id"]
    with pytest.raises(ValueError, match="Смешение"):
        holdout.paired_jobs("trust", False, dict(cfg, request_timeout_s=60))
