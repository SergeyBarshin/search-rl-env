import pytest

from search_rl_env.overnight import matrix


def test_order_and_missing_index(tmp_path, monkeypatch):
    (tmp_path / "browse.json").write_text("{}")
    monkeypatch.setattr(matrix.run, "DATA", tmp_path)
    monkeypatch.setattr(matrix.run, "PATHS", {"browse": (tmp_path / "index", None)})
    assert matrix.next_block([], 20, set()) is None
    (tmp_path / "index").touch()
    assert matrix.next_block([], 20, set()).stage == "smoke"
    assert matrix.next_block([], 20, {"browse"}) is None
    assert list(matrix.blocks(20))[-1] == ("full", "large", 20)


def test_separate_series():
    row = dict(benchmark="browse", split="evaluation", budget="medium", trace="runs/x", protocol="one")
    assert list(
        matrix.refresh([row, dict(row, split="calibration"), dict(row, trace="runs/technical/x")])
    ) == [row]
    with pytest.raises(ValueError):
        list(matrix.refresh([row, dict(row, protocol="two")]))


def test_no_double_count(tmp_path, monkeypatch):
    a, b = tmp_path / "a", tmp_path / "b"
    record = dict(status="completed", trace="same", llm_calls=1, cost=0.1)
    matrix.run.write(a, record)
    matrix.run.write(b, dict(record, status="planned"))
    monkeypatch.setattr(matrix, "snapshots", lambda: [a, b])
    monkeypatch.setattr(matrix, "ROOT", tmp_path)
    assert matrix.accounting(matrix.inventory())["observed_usd"] == 0.1


def test_timeout_reserve(tmp_path, monkeypatch):
    monkeypatch.setattr(matrix, "ROOT", tmp_path)
    trace = tmp_path / "timeout.json"
    matrix.run.write(trace, {"trace": {"calls": [{"raw": {"cost": 0.001}}, {"error": "model_timeout"}]}})
    result = matrix.accounting([{"trace": str(trace), "llm_calls": 2, "status": "error", "cost": None}])
    assert result["observed_usd"] == 0.001
    assert result["reserve_usd"] == 0.01
    assert result["unknown_cost"] == result["unanswered"] == 1
    assert result["unpriced"] == 0


def test_unanswered_hotpot_stays_in_f1_denominator():
    from search_rl_env.overnight.report import prepare

    groups = prepare(
        [dict(benchmark="hotpot", budget="small", mode="C", task_id="x", model="mock", status="error")]
    )
    row = next(iter(groups.values()))["C"]["x", 0]
    assert row["quality"] == row["f1"] == 0
    assert row.get("sp_f1") is None


def test_reduced_reserve_never_exceeds_balance():
    from argparse import Namespace

    info = {"observed_usd": 1.4, "reserve_usd": 0.03}
    cfg = {"batch_stop_usd": 0.5}
    args = Namespace(benchmark="trust", budget="medium")
    assert matrix.allowance(args, info, cfg, True) is None
    args.benchmark = "hotpot"
    assert matrix.allowance(args, info, cfg, True) == 0.035
    assert matrix.allowance(args, info, cfg, False) is None
    info["observed_usd"] = 1.46
    assert matrix.allowance(args, info, cfg, True) is None
