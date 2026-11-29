"""Replay the selected questions on their pinned tables and passages."""

import argparse
import asyncio
import json
import re
import sqlite3
import unicodedata
from collections import Counter
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import unquote
from zipfile import ZipFile

from search_rl_env.search.local import SQLiteSnapshot, digest_file
from search_rl_env.search.server import ReadRequest, SearchRequest, SearchStore, build_snapshot

HERE = Path(__file__).resolve().parent
ARCHIVE_REVISION = "f4ed68e54e25c495f63d309de0b89c0f97b3c508"
ARCHIVE_HASH = "8f8f708f485e38a6114cf7d246e6ac00eb6f7705a9e5b740ab2ef499b864da43"
HOCKEY_DB_HASH = "2987cba3921e2544fcd4603eccf5ff97b17f63103d8feb6fb908d55eb5bd9ba2"
HOCKEY_CORPUS_HASH = "7b8bfe4c2ba78e63233f20e496a14038bcfb16c970716b24b99ccf20c5e39cf5"


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def identifier(value: str) -> str:
    return '"' + value.replace('"', '""') + '"'


def normalized(value: str) -> str:
    plain = unicodedata.normalize("NFKD", value).encode("ascii", "ignore").decode()
    return " " + " ".join(re.findall(r"[^\W_]+", plain.casefold())) + " "


def build_table(path: Path, table: dict) -> None:
    """Keep the original column labels and text cell values in SQLite."""
    columns = [
        identifier(cell[0] or f"column_{index}") + " TEXT"
        for index, cell in enumerate(table["header"], start=1)
    ]
    values = [[cell[0] for cell in row] for row in table["data"]]
    placeholders = ", ".join("?" for _ in columns)
    with sqlite3.connect(path) as connection:
        connection.execute(f"CREATE TABLE source_table ({', '.join(columns)})")
        connection.executemany(f"INSERT INTO source_table VALUES ({placeholders})", values)


def load_wikitables(archive: ZipFile, table_id: str) -> tuple[dict, list[dict]]:
    prefix = f"WikiTables-WithLinks-{ARCHIVE_REVISION}"
    table = json.loads(archive.read(f"{prefix}/tables_tok/{table_id}.json"))
    passages = json.loads(archive.read(f"{prefix}/request_tok/{table_id}.json"))
    documents = [
        {"doc_id": key, "title": unquote(key.removeprefix("/wiki/")).replace("_", " "),
         "text": value}
        for key, value in passages.items() if value.strip()
    ]
    return table, documents


def find_evidence(
    store: SearchStore, task_id: str, query: str, reference: dict
) -> dict:
    hits = store.search(SearchRequest(corpus_id=task_id, query=query))["hits"]
    for hit in hits:
        if hit["doc_id"] == reference["passage_path"]:
            return hit
    raise AssertionError(f"{task_id}: expected evidence absent from the top ten")


async def replay(
    store: SearchStore,
    db: SQLiteSnapshot,
    task: dict,
    reference: dict,
    documents: dict,
    table: dict | None,
) -> tuple[int, bool]:
    task_id = task["task_id"]
    statement = reference["sql"]
    query = reference["search_query"]
    if task["direction"] == "s2a":
        hit = find_evidence(store, task_id, query, reference)
        if task["source_table_id"] == "hockey":
            matches = re.search(r"Cup victory until (\d{4})", hit["snippet"])
            assert matches is not None, task_id
            assert int(matches.group(1)) == reference["intermediate"], task_id
            statement = statement.rsplit("=", 1)[0] + "=" + matches.group(1)
        else:
            assert table is not None
            column = reference["link_column"]
            linked = [row[column][0] for row in table["data"] if hit["doc_id"] in row[column][1]]
            assert linked == [reference["intermediate"]], task_id
            quoted = "'" + linked[0].replace("'", "''") + "'"
            prefix, expected = statement.split(" WHERE ", 1)
            header, literal = expected.split(" = ", 1)
            assert literal == quoted, task_id
            statement = f"{prefix} WHERE {header} = {quoted}"
            answer = normalized(reference["answer"])
            assert all(answer not in normalized(doc["text"]) for doc in documents.values()), task_id

    result = await db.query(statement)
    assert not result.truncated and result.rows == reference["expected_rows"], task_id
    if task["direction"] == "a2s":
        entity = result.rows[0][0]
        assert entity == reference["intermediate"], task_id
        _, separator, tail = query.partition(reference["intermediate"])
        assert separator and tail, task_id
        hit = find_evidence(store, task_id, entity + tail, reference)

    text = documents[hit["doc_id"]]["text"]
    assert sha256(text.encode()).hexdigest() == reference["passage_sha256"], task_id
    start, end = reference["passage_start"], reference["passage_end"]
    assert 0 <= start < end <= len(text) and text[start:end].strip(), task_id
    retrieved = store.read(ReadRequest(
        corpus_id=task_id, doc_id=hit["doc_id"], offset=start, limit=end - start
    ))
    assert retrieved["text"] == text[start:end], task_id
    snippet = normalized(hit["snippet"])
    evidence_visible = normalized(text[start:end]) in snippet
    if task["direction"] == "a2s" and table is not None:
        answer = normalized(reference["attested_answer"])
        assert answer in normalized(text[start:end]), task_id
        assert all(answer not in normalized(cell[0]) for row in table["data"] for cell in row), task_id
        evidence_visible = answer in snippet
        column = reference["link_column"]
        selected = await db.query(statement.replace("SELECT ", "SELECT rowid, ", 1))
        assert len(selected.rows) == 1, task_id
        row_number, selected_entity = selected.rows[0]
        assert selected_entity == entity, task_id
        assert table["data"][row_number - 1][column][1] == [hit["doc_id"]], task_id
    return hit["rank"], evidence_visible


async def verify(args: argparse.Namespace) -> None:
    assert digest_file(args.tables_archive) == ARCHIVE_HASH, "WikiTables archive revision"
    assert digest_file(args.hockey_corpus) == HOCKEY_CORPUS_HASH, "KILT corpus revision"
    hockey_docs = read_jsonl(args.hockey_corpus)
    tasks = read_jsonl(HERE / "questions.jsonl")
    refs = read_jsonl(HERE / "references.jsonl")
    references = {reference["task_id"]: reference for reference in refs}
    ids = {task["task_id"] for task in tasks}
    assert len(tasks) == len(refs) == len(ids) == len(references) == 100
    assert ids == references.keys()
    assert len({task["question"] for task in tasks}) == 100
    assert Counter(task["direction"] for task in tasks) == {"s2a": 50, "a2s": 50}
    groups = Counter(ref["source_group"] for ref in refs)
    assert len(groups) == 99 and groups["hockey-toronto-arenas"] == 2

    ranks = Counter()
    visible = Counter()
    with ZipFile(args.tables_archive) as archive, TemporaryDirectory() as temporary:
        root = Path(temporary)
        for task in tasks:
            task_id, table_id = task["task_id"], task["source_table_id"]
            reference = references[task_id]
            table = None
            if table_id == "hockey":
                docs, db_path, db_revision = hockey_docs, args.hockey_db, HOCKEY_DB_HASH
            else:
                stem = root / task_id
                db_path = stem.with_suffix(".db")
                table, docs = load_wikitables(archive, table_id)
                assert table["url"] == reference["source_table_url"], task_id
                build_table(db_path, table)
                db_revision = digest_file(db_path)

            source = root / f"{task_id}.jsonl"
            with source.open("w", encoding="utf-8") as file:
                for doc in docs:
                    file.write(json.dumps(doc, ensure_ascii=False) + "\n")
            index = root / f"{task_id}.sqlite"
            build_snapshot(source, index, task_id)
            store = SearchStore(index)
            db = SQLiteSnapshot(db_path, table_id, db_revision)
            try:
                rank, evidence_visible = await replay(
                    store, db, task, reference, {doc["doc_id"]: doc for doc in docs}, table
                )
            finally:
                await db.aclose()
            ranks[rank] += 1
            visible[task["direction"]] += evidence_visible
            print(json.dumps({"task_id": task_id, "evidence_rank": rank,
                              "evidence_visible": evidence_visible, "sql_match": True}))

    print(json.dumps({"total": len(tasks), "directions": {"s2a": 50, "a2s": 50},
                      "evidence_ranks": dict(sorted(ranks.items())), "visible_in_snippet": visible}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tables-archive", required=True, type=Path)
    parser.add_argument("--hockey-db", required=True, type=Path)
    parser.add_argument("--hockey-corpus", required=True, type=Path)
    asyncio.run(verify(parser.parse_args()))
