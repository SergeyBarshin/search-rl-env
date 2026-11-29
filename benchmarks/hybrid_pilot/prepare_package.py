"""Prepare the public agent inputs and independent evaluator references."""

import argparse
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from zipfile import ZipFile

from search_rl_env.contracts import AgentTask
from search_rl_env.search.local import digest_file
from search_rl_env.search.server import build_snapshot

from verify_selection import (
    ARCHIVE_HASH, ARCHIVE_REVISION, HERE, HOCKEY_CORPUS_HASH, HOCKEY_DB_HASH,
    build_table, load_wikitables, read_jsonl,
)

HARNESS_REVISION = "5078c39c26b368e36085bbc5e528486eb247e182"
HARNESS_SOURCE = "https://raw.githubusercontent.com/SergeyBarshin/search-rl-env"
HOCKEY_FIXTURES = f"{HARNESS_SOURCE}/{HARNESS_REVISION}/examples/fixtures/hydra"
SOURCES = {
    "wikitables.zip": (
        f"https://codeload.github.com/wenhuchen/WikiTables-WithLinks/zip/{ARCHIVE_REVISION}",
        ARCHIVE_HASH,
    ),
    "hockey.sqlite": (
        "https://huggingface.co/datasets/ibm-research/VAKRA/resolve/"
        "1388b9f1aaed887a73957eba651a6c2034010476/databases/hockey/hockey.sqlite",
        HOCKEY_DB_HASH,
    ),
    "hockey-corpus.jsonl": (f"{HOCKEY_FIXTURES}/corpus.jsonl", HOCKEY_CORPUS_HASH),
    "hockey-provenance.json": (
        f"{HOCKEY_FIXTURES}/provenance.json",
        "9c54f1dbae7fb6849bae2d40e3db8773a98c178f80d0710c67c305c52d6922af",
    ),
}
MAX_SNIPPET_CHARS = 3000


def source_file(cache: Path, name: str) -> Path:
    url, checksum = SOURCES[name]
    target = cache / name
    if not target.exists():
        with TemporaryDirectory(dir=cache) as directory:
            downloaded = Path(directory) / name
            with urlopen(url, timeout=90) as response, downloaded.open("wb") as file:
                shutil.copyfileobj(response, file)
            if digest_file(downloaded) != checksum:
                raise ValueError(f"Unexpected SHA-256 for downloaded {name}")
            downloaded.replace(target)
    if digest_file(target) != checksum:
        raise ValueError(f"Unexpected SHA-256 for cached {target}")
    return target


def write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8"
    )


def format_question(row: dict) -> str:
    instructions = {
        "hybrid-s2a-001": "Return three answer strings in order: year, rank, goal differential.",
        "hybrid-a2s-001": "Return three answer strings in order: team, goal deficit, date YYYY-MM-DD.",
    }
    default = (
        "Return the requested cell as a single answer string, keeping its value and units."
        if row["direction"] == "s2a"
        else "Return the requested fact as one concise answer string, including units when applicable."
    )
    question = row["question"].removesuffix(" Cite the passage.")
    return f'{question}\n{instructions.get(row["task_id"], default)} Cite one supporting document ID.'


def prepare(output: Path, cache: Path) -> None:
    output = output.resolve()
    if output.exists():
        raise FileExistsError(output)
    cache.mkdir(parents=True, exist_ok=True)
    inputs = {name: source_file(cache, name) for name in SOURCES}
    hockey_docs = read_jsonl(inputs["hockey-corpus.jsonl"])
    hockey_pages = json.loads(inputs["hockey-provenance.json"].read_text(encoding="utf-8"))
    hockey_pages = hockey_pages["corpus"]["row_to_wikipedia_id"]
    rows = read_jsonl(HERE / "questions.jsonl")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temporary, ZipFile(inputs["wikitables.zip"]) as archive:
        package = Path(temporary) / "package"
        public = package / "public"
        private = package / "private"
        public.mkdir(parents=True)
        private.mkdir()
        tasks, datasets = [], {}
        for row in rows:
            task_id, source_id = row["task_id"], row["source_table_id"]
            dataset_id = "hockey" if source_id == "hockey" else task_id
            if dataset_id not in datasets:
                folder = public / "datasets" / dataset_id
                folder.mkdir(parents=True)
                database, corpus, index = (
                    folder / "source.sqlite", folder / "corpus.jsonl", folder / "search.sqlite"
                )
                if source_id == "hockey":
                    documents = hockey_docs
                    shutil.copyfile(inputs["hockey.sqlite"], database)
                    links = {
                        doc["doc_id"]: f'https://en.wikipedia.org/?curid={hockey_pages[doc["doc_id"]]}'
                        for doc in documents
                    }
                    table_url = SOURCES["hockey.sqlite"][0]
                else:
                    table, documents = load_wikitables(archive, source_id)
                    build_table(database, table)
                    links = {doc["doc_id"]: "https://en.wikipedia.org" + doc["doc_id"]
                             for doc in documents}
                    table_url = table["url"]
                if max(len(doc.get("title", "")) + 1 + len(doc["text"])
                       for doc in documents) > MAX_SNIPPET_CHARS:
                    raise ValueError(f"Corpus exceeds the snippet limit for {dataset_id}")
                write_jsonl(corpus, documents)
                search = build_snapshot(corpus, index, dataset_id)
                attribution = folder / "attribution.json"
                write_json(attribution, {"table": table_url, "documents": links,
                                         "text_terms": "https://foundation.wikimedia.org/wiki/Policy:Terms_of_Use"})
                datasets[dataset_id] = {
                    "dataset_id": dataset_id,
                    "db_id": source_id,
                    "corpus_id": dataset_id,
                    "corpus_revision": search["corpus_revision"],
                    "index_revision": search["index_revision"],
                    "assets": {str(path.relative_to(public)): digest_file(path)
                               for path in (database, corpus, index, attribution)},
                }
            task = AgentTask(
                task_id=task_id, question=format_question(row), language="en",
                corpus_id=dataset_id, corpus_revision=datasets[dataset_id]["corpus_revision"],
            )
            tasks.append(task.model_dump())
        write_jsonl(public / "tasks.jsonl", tasks)
        write_json(public / "manifest.json", {
            "version": 1, "harness_revision": HARNESS_REVISION, "count": len(tasks),
            "tasks_sha256": digest_file(public / "tasks.jsonl"),
            "snippet_chars": MAX_SNIPPET_CHARS, "datasets": datasets,
            "sources": {name: {"url": url, "sha256": checksum}
                        for name, (url, checksum) in SOURCES.items()},
        })
        shutil.copyfile(HERE / "references.jsonl", private / "references.jsonl")
        write_json(private / "manifest.json", {
            "references_sha256": digest_file(private / "references.jsonl"),
            "tasks_sha256": digest_file(public / "tasks.jsonl"),
        })
        write_json(public / "attribution.json", {
            "questions": {
                "source": "https://github.com/wenhuchen/HybridQA",
                "authors": ["Wenhu Chen", "Hanwen Zha", "Zhiyu Chen", "Wenhan Xiong",
                            "Hong Wang", "William Yang Wang"],
                "license": "https://creativecommons.org/licenses/by/4.0/",
                "changes": "Selected and adapted questions for SQL and passage search",
            },
            "hockey": f"{HOCKEY_FIXTURES.replace(HARNESS_SOURCE, 'https://github.com/SergeyBarshin/search-rl-env/blob')}/ATTRIBUTION.md",
            "wikitables": f"https://github.com/wenhuchen/WikiTables-WithLinks/tree/{ARCHIVE_REVISION}",
            "wiki_text_terms": "https://foundation.wikimedia.org/wiki/Policy:Terms_of_Use",
            "changes": "Converted table cells to SQLite and linked texts to JSONL",
        })
        package.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.output, args.cache)
