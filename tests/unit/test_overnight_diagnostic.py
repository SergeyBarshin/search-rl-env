import csv

from search_rl_env.overnight import diagnostic, judge


def test_word_boundaries_abstentions_and_ambiguous_values():
    assert diagnostic.detect("Новый–город.", "НОВЫЙ город")["mention"]
    assert not diagnostic.detect("Новый городок", "Новый город")["mention"]
    assert not diagnostic.detect("Новый большой город", "новый город")["mention"]
    for ambiguous in ["yes", "2000123", None, "A.B."]:
        assert diagnostic.detect("yes 2000123 A.B.", ambiguous)["mention"] is None
    flagged = diagnostic.detect("Не удалось установить, был ли это Лондон.", "Лондон")
    assert flagged["mention"] and flagged["refusal_marker"] and not flagged["non_refusal_mention"]
    assert diagnostic.detect("I cannot verify this.", "London")["refusal_marker"]
    assert diagnostic.detect("", "London")["refusal_marker"] is None


def test_diagnostic_no_labels_in_output(tmp_path, monkeypatch):
    monkeypatch.setattr(judge, "PRIVATE", tmp_path)
    (tmp_path / "browse.jsonl").touch()
    monkeypatch.setattr(judge, "references", lambda benchmark: {"1": "London"})
    source = tmp_path / "input.jsonl"
    dest = tmp_path / "diagnostics"
    judge.write(source, [dict(mode=m, benchmark="browse", budget="small", model="fixture",
                              task_id="1", status="completed", answer=a)
                         for m, a in zip("ABC", ("unknown", "probably London", "London"))])
    diagnostic.analyze(source, dest)
    assert all("London" not in p.read_text() for p in dest.iterdir())
    with (dest / "pairs.csv").open() as stream:
        first = next(csv.DictReader(stream))
    assert first["pair"] == "B-A" and float(first["delta"]) == 1
