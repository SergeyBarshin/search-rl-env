import json

import pytest

from search_rl_env.overnight import judge


@pytest.fixture
def saved(tmp_path, monkeypatch):
    monkeypatch.setattr(judge, "PRIVATE", tmp_path)
    judge.references.cache_clear()
    path = tmp_path / "trust.jsonl"
    judge.write(path, [dict(query_id="7", query="Пример", answer="Северный полюс")])
    judge.write(tmp_path / "trust.manifest.json", [dict(sha256=judge.digest(path))])
    source = tmp_path / "source.jsonl"
    judge.write(source, [dict(benchmark="trust", mode=mode, model="test", status="completed", task_id="7",
                              answer=answer, backend_ids=["12_1", "12_2"], tool_calls=2)
                         for mode, answer in zip("ABC", ("северный  полюс", "юг", "нет"))])
    yield source
    judge.references.cache_clear()


def test_local_match(saved, tmp_path):
    result = tmp_path / "new.jsonl"
    judge.rescore(saved, result)
    assert [r["quality"] for r in judge.read(result)] == [1, 0, 0]
    assert judge.exact_match("trust", "8", "юг") is None
    assert judge.exact_match("browse", "7", "юг") is None
    assert "Северный полюс" not in result.read_text()


def test_export_import_judge(saved, tmp_path):
    dest = tmp_path / "runs"
    assert judge.export(saved, dest)["commands"] == 3
    assert all("Северный полюс" not in p.read_text() for p in dest.glob("*/*.json"))
    for verdict, row in zip((True, False, None), judge.read(saved)):
        group, stem = judge.key(row)
        exported = json.loads((dest / group / f"{stem}.json").read_text())
        assert exported["result"][-1] == dict(type="output_text", output=row["answer"])
        if verdict is not None:
            judge.write(tmp_path / "eval" / group / f"{stem}_eval.json", [
                dict(query_id="7", response=row["answer"], judge_result=dict(correct=verdict),
                     model_info=dict(judge_model=judge.JUDGE))])
    result = tmp_path / "rescored.jsonl"
    judge.rescore(saved, result, tmp_path / "eval")
    assert [r["quality"] for r in judge.read(result)] == [1, 0, None]
    assert [r["judge_error"] for r in judge.read(result)] == [False, False, True]
    with pytest.raises(ValueError):
        judge.rescore(saved, saved)
