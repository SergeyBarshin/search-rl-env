import math

import pytest

from search_rl_env.overnight.standalone import (
    choose,
    fixed_split,
    metrics,
    rank_documents,
)


def test_disjoint_and_reproducible():
    ids = list(map(str, range(830)))
    split = fixed_split("browse", ids)
    assert fixed_split("browse", reversed(ids)) == split
    assert len(split["calibration"]) == 83
    assert not set(split["calibration"]) & set(split["evaluation"])
    assert set(split["calibration"] + split["evaluation"]) == set(ids)


def test_unique_doc_cutoff():
    source = {"a": ("1", 1000), "b": ("1", 200), "c": ("2", 150)}
    assert rank_documents(list(source), source, 2, 2) == (["1"], ["a"], 900)
    assert rank_documents(list(source), source, 3, 2) == (["1", "2"], ["a", "c"], 1050)


def test_binary_document_metrics():
    stats = metrics(["a", "a", "b"], {"b", "c"})
    assert stats["rr"] == 0.5
    assert stats["recall_5"] == stats["recall_1000"] == 0.5
    assert stats["precision_10"] == 0.1
    assert stats["ndcg_10"] == pytest.approx(1 / (1 + math.log2(3)))
    assert metrics(["a"], {"a"})["ndcg_10"] == 1
    assert set(metrics([], {"a"}).values()) == {0}
    with pytest.raises(ValueError):
        metrics(["a"], set())


def test_calibration_only():
    def row(profile, score, partition="calibration", judgments="evidence"):
        return {
            "id": "1",
            "profile": profile,
            "metrics": {"recall_10": score},
            "judgments": judgments,
            "split": partition,
        }

    choice = choose(
        [
            row("bm25_10_5", 0.1),
            row("bm25_25_10", 0.1),
            row("qwen25", 0.2),
            row("rrf", 1, "evaluation"),
            row("rrf", 1, judgments="gold"),
            row("rrf_full", 1),
        ]
    )
    assert choice["bm25"] == "bm25_10_5"
    assert choice["fixed"] == "qwen25"
    assert choice["oracle"] == 0.2


def test_trust_parent_ids_and_chunk_order():
    from search_rl_env.overnight.standalone import parent_documents

    rows = [("7_11", "b"), ("7_2", "a"), ("42_0", "c")]
    docs = list(parent_documents(rows))
    assert [(d["doc_id"], d["text"]) for d in docs] == [("7", "a\n\nb"), ("42", "c")]
    with pytest.raises(ValueError):
        list(parent_documents([("1_3", "x"), ("1_3", "b")]))


def test_standalone_on_real_fts(tmp_path, monkeypatch):
    import json

    from search_rl_env.overnight import standalone as runner

    monkeypatch.setattr(runner, "ROOT", tmp_path)
    folder = tmp_path / "hotpot"
    folder.mkdir()
    (folder / "queries.tsv").write_text("".join(f"{i}\tred\n" for i in range(10)))
    (folder / "qrel_evidence.txt").write_text("".join(f"{i} 0 red 1\n" for i in range(10)))
    (folder / "source.json").write_text('{"revision":"fixture"}')
    runner.build_agent_snapshot(
        [{"doc_id": "red", "text": "red"}, {"doc_id": "blue", "text": "blue"}],
        tmp_path / "hotpot.sqlite",
        corpus_id="fixture",
    )
    runner.evaluate("hotpot")
    assert json.loads((tmp_path / "hotpot-choice.json").read_text())["oracle"] == 1
    assert len((tmp_path / "hotpot-bm25_full.trec").read_text().splitlines()) == 9
    runner.evaluate("hotpot")
    assert len(list((tmp_path / "hotpot-cache").glob("*.json"))) == 1
    (folder / "qrel_evidence.txt").write_text("".join(f"{i} 0 red 1\n{i} 0 absent 1\n" for i in range(10)))
    runner.evaluate("hotpot", limit=2, calibration_limit=1)
    manifest = json.loads((tmp_path / "hotpot-manifest.json").read_text())
    assert len(manifest["sampled"]["evaluation"]) == 2
    assert manifest["coverage"]["evidence"]["affected_queries"] == 10
    assert json.loads((tmp_path / "hotpot-choice.json").read_text())["oracle"] == 0.5


def test_trust_interleaved_shards(tmp_path):
    pa = pytest.importorskip("pyarrow")
    import pyarrow.parquet as pq

    from search_rl_env.overnight.standalone import parent_documents, trust_rows

    paths = [tmp_path / "a.parquet", tmp_path / "b.parquet"]
    pq.write_table(pa.table({"docid": ["7_2", "42_0"], "text": ["a", "c"]}), paths[0])
    pq.write_table(pa.table({"docid": ["7_11"], "text": ["b"]}), paths[1])
    docs = list(parent_documents(trust_rows(paths)))
    assert {d["doc_id"]: d["text"] for d in docs} == {"7": "a\n\nb", "42": "c"}
