"""Score saved harness episodes with private hybrid benchmark references."""

import argparse
import json
import re
import unicodedata
from datetime import datetime
from hashlib import sha256
from pathlib import Path

from search_rl_env.contracts.types import EpisodeResult, StopReason
from search_rl_env.search.local import digest_file

from verify_selection import read_jsonl


def canonical(value: str) -> str:
    text = " ".join(unicodedata.normalize("NFKC", value).casefold().split())
    text = text.replace("−", "-").replace("’", "'").replace("–", "-")
    for pattern in ("%Y-%m-%d", "%B %d, %Y", "%d %B %Y"):
        try:
            return datetime.strptime(text.replace(" ,", ","), pattern).date().isoformat()
        except ValueError:
            pass
    text = re.sub(r"\s*([,.:;/()'\$%])\s*", r"\1", text)
    text = re.sub(r"(?<=\d),(?=\d{3}(?:\D|$))", "", text)
    if re.fullmatch(r"[+-]?\d+", text):
        return str(int(text))
    return text


def load_references(private: Path, public: Path) -> dict[str, dict]:
    manifest = json.loads((private / "manifest.json").read_text(encoding="utf-8"))
    path = private / "references.jsonl"
    if (
        digest_file(path) != manifest["references_sha256"]
        or digest_file(public / "tasks.jsonl") != manifest["tasks_sha256"]
    ):
        raise ValueError("Reference package does not match the public task snapshot")
    rows = read_jsonl(path)
    references = {row["task_id"]: row for row in rows}
    task_ids = {row["task_id"] for row in read_jsonl(public / "tasks.jsonl")}
    if len(references) != len(rows) or references.keys() != task_ids:
        raise ValueError("Reference task IDs do not match the public task IDs")
    return references


def seen_evidence(result: EpisodeResult, reference: dict, document: str) -> bool:
    if sha256(document.encode()).hexdigest() != reference["passage_sha256"]:
        raise ValueError(f"Evidence document hash mismatch for {result.task_id}")
    start, end = reference["passage_start"], reference["passage_end"]
    if not 0 <= start < end <= len(document):
        raise ValueError(f"Invalid evidence bounds for {result.task_id}")
    fragment = document[start:end]
    for message in result.history:
        if message["role"] == "tool":
            observation = json.loads(message["content"])
            for hit in observation.get("hits", []):
                if hit["doc_id"] == reference["passage_path"] and fragment in hit["snippet"]:
                    return True
    return False


def score(result: EpisodeResult, reference: dict, document: str) -> dict:
    expected = reference["answer"]
    expected = expected if isinstance(expected, list) else [expected]
    actual = result.answer or []
    answer_correct = [canonical(part) for part in actual] == [
        canonical(str(part)) for part in expected
    ]
    evidence_seen = seen_evidence(result, reference, document)
    citation_correct = result.selected_document_ids == [reference["passage_path"]] and evidence_seen
    passed = result.stop_reason == StopReason.FINISHED and answer_correct and citation_correct
    return {
        "task_id": result.task_id,
        "stop_reason": result.stop_reason.value,
        "answer_correct": answer_correct,
        "citation_correct": citation_correct,
        "evidence_seen": evidence_seen,
        "passed": passed,
    }


def evaluate(public: Path, private: Path, episodes: Path) -> list[dict]:
    references = load_references(private, public)
    tasks = {row["task_id"]: row for row in read_jsonl(public / "tasks.jsonl")}
    manifest = json.loads((public / "manifest.json").read_text(encoding="utf-8"))
    results = [EpisodeResult.model_validate_json(line)
               for line in episodes.read_text(encoding="utf-8").splitlines()]
    if {result.task_id for result in results} != tasks.keys() or len(results) != len(tasks):
        raise ValueError("Expected exactly one saved episode per public task")
    documents = {}
    scores = []
    for result in results:
        task = tasks[result.task_id]
        if result.task.model_dump() != task:
            raise ValueError(f"Episode input differs from the public task {result.task_id}")
        corpus_id = task["corpus_id"]
        if corpus_id not in documents:
            path = f"datasets/{corpus_id}/corpus.jsonl"
            if digest_file(public / path) != manifest["datasets"][corpus_id]["assets"][path]:
                raise ValueError(f"Corpus hash mismatch for {corpus_id}")
            documents[corpus_id] = {
                row["doc_id"]: row["text"] for row in read_jsonl(public / path)
            }
        reference = references[result.task_id]
        scores.append(score(result, reference, documents[corpus_id][reference["passage_path"]]))
    return scores


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--public", type=Path, required=True)
    parser.add_argument("--private", type=Path, required=True)
    parser.add_argument("--episodes", type=Path, required=True)
    args = parser.parse_args()
    scores = evaluate(args.public, args.private, args.episodes)
    for result in scores:
        print(json.dumps(result))
    print(json.dumps({"total": len(scores), "passed": sum(result["passed"] for result in scores)}))
