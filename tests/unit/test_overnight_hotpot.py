"""Независимые синтетические проверки, без загрузки бенчмарка."""

import bz2
import io
import json
import sqlite3
import tarfile
from contextlib import closing

import pytest

from search_rl_env.overnight import hotpot
from search_rl_env.overnight.backend import Backend


def test_answer_normalization_and_binary_mismatch():
    assert hotpot._metrics("The Bee!", "bee", None, [])["em"] == 1
    assert hotpot._metrics("yes indeed", "yes", None, [])["f1"] == 0
    assert hotpot._metrics("yes", "yes indeed", None, [])["f1"] == 0
    assert hotpot._metrics("wrong", "true", None, [])["em"] == 0


def test_partial_support_and_joint_metric():
    scores = hotpot._metrics("red fox", "fox", [["x", 1], ["x", 1]], [["x", 1], ["y", 2]])
    assert scores["f1"] == scores["sp_f1"] == pytest.approx(2 / 3)
    assert scores["joint_f1"] == 0.5
    assert scores["sp_em"] == scores["joint_em"] == 0


def test_score_answer_and_support(tmp_path, monkeypatch):
    monkeypatch.setattr(hotpot, "DATA", tmp_path)
    monkeypatch.setattr(hotpot, "ROOT", tmp_path)
    with closing(sqlite3.connect(tmp_path / "labels.sqlite")) as db, db:
        db.execute("CREATE TABLE labels (id, answer, facts)")
        db.execute("INSERT INTO labels VALUES ('q','UK',?)", (json.dumps([["London", 0]]),))
    prediction = json.dumps(dict(answer="UK", sp=[["London", 0]]))
    with closing(sqlite3.connect(tmp_path / "hotpot.sqlite")) as db, db:
        db.execute("CREATE TABLE manifest (value)")
        revision = f"stanford-abstracts:{hotpot.STANFORD_MD5}"
        db.execute("INSERT INTO manifest VALUES (?)", (json.dumps({"corpus_revision": revision}),))
        db.commit()
        assert set(hotpot.score("q", prediction).values()) == {1.0}
        assert hotpot.score("q", "UK")["sp_f1"] is None
        assert hotpot.score("q", '{"answer":"UK","sp":[["foo",true]]}')["sp_f1"] is None
        db.execute("UPDATE manifest SET value=?", (json.dumps({"corpus_revision": "BeIR/hotpotqa:xyz"}),))
        db.commit()
        result = hotpot.score("q", prediction)
        assert result["sp_em"] is result["joint_f1"] is None
        assert result["f1"] == 1
        with pytest.raises(KeyError):
            hotpot.score("missing", prediction)


def test_archive_sentence_indices_and_retrieval(tmp_path):
    path = tmp_path / "wiki.tar.bz2"
    doc = dict(id="45", title="Example City", text=["Apple.", " Pear."])
    row = bz2.compress(json.dumps(doc).encode() + b"\n")
    with tarfile.open(path, "w:bz2") as stream:
        member = tarfile.TarInfo("AA/wiki_01.bz2")
        member.size = len(row)
        stream.addfile(member, io.BytesIO(row))
    snapshot = tmp_path / "test.sqlite"
    hotpot.build_agent_snapshot(hotpot._documents(hotpot._stanford(path)), snapshot, corpus_id="hotpot")
    backend = Backend(snapshot)
    results = backend.search("Pear", top_k=1, chars=128, candidates=10)
    assert results[0]["document_id"] == "Example%20City"
    assert results[0]["title"] == "Example City"
    assert results[0]["text"] == "[0] Apple. [1]  Pear."
    assert backend.open("Example%20City", 11, chars=128)[0]["text"].startswith("[1]")
    assert backend.find(["Example%20City"], "apple", top_k=1, chars=128)[0]["match_offset"] == 4


def test_prepare_keeps_private_fields_separate(tmp_path, monkeypatch):
    from search_rl_env.evaluation.retrieval import read_evidence, read_questions

    def fake_parquet(path, columns):
        assert "context" not in columns
        for i in range(7405):
            row = dict(id=str(i), question=f"Question {i}", answer="private answer",
                       supporting_facts=dict(title=["Example City", "A/B"], sent_id=[0, 3]))
            yield {column: row[column] for column in columns}

    monkeypatch.setattr(hotpot, "ROOT", tmp_path)
    monkeypatch.setattr(hotpot, "DATA", tmp_path / "hotpot")
    monkeypatch.setattr(hotpot, "_parquet", fake_parquet)
    monkeypatch.setattr(hotpot, "digest_file", lambda path: hotpot.DEV_SHA)
    hotpot.prepare()
    queries = read_questions(hotpot.DATA / "queries.tsv")
    labels = read_evidence(hotpot.DATA / "qrel_evidence.txt")
    assert len(queries) == len(labels) == 7405
    assert queries["17"] == "Question 17"
    assert labels["17"] == {"Example%20City", "A%2FB"}
    assert hotpot.score("17", "private answer")["em"] == 1.0
    assert hotpot.score("17", "wrong")["em"] == 0.0
    assert hotpot.score("17", '{"answer":"ok","sp":[["A/B",3]]}')["sp_f1"] is None


def test_beir_blank_abstract_keeps_title():
    counters = {"title_only": 0}
    docs = list(hotpot._documents([("Old City", "  "), ("X", "Text")], counters))
    assert docs[0] == dict(doc_id="Old%20City", title="Old City", text="Old City")
    assert docs[1]["text"] == "Text"
    assert counters == {"title_only": 1}
