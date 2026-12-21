"""Экспорт разрешённой проекции поисковых действий из локального архива."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from search_rl_env.search.local import digest_file


def _json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def _looks_like_query(query):
    return isinstance(query, str) and bool(query.strip())


def replay_rows(episode, panel, source):
    task = episode["task"]
    config = episode["config"]
    # Все попытки и ходы задачи получают один ключ. Это диагностический архив.
    group = f"{panel}:{episode['task_id']}"
    previous_queries = []
    seen = {}
    position = 0
    for step in episode["trajectory"]:
        for action in step["actions"]:
            position += 1
            if action["name"] != "search":
                continue
            try:
                args = json.loads(action["arguments"])
            except (TypeError, ValueError):
                args = None
            args = args if isinstance(args, dict) else {}
            queries = args.get("queries", [args.get("query")])
            valid = isinstance(queries, list) and 1 <= len(queries) <= 3 and all(
                _looks_like_query(query) for query in queries
            )
            result = action["result"]
            hits = [
                {key: hit[key] for key in ("doc_id", "rank", "snippet", "chunk_id", "title",
                                           "section", "offset", "end_offset") if key in hit}
                for hit in result.get("hits", []) if result.get("ok") is True
            ]
            error = result.get("error")
            yield {
                "panel": panel, "task_id": episode["task_id"], "group_id": group,
                "episode_id": episode["episode_id"], "seed": config.get("seed"),
                "corpus_id": task["corpus_id"], "corpus_revision": task.get("corpus_revision"),
                "step": step["step"], "action_position": position, "tool_call_id": action["tool_call_id"],
                "source": source, "question": task["question"],
                "queries": queries if valid else [], "query_parsed": valid,
                "requested_top_k": args.get("top_k") if type(args.get("top_k")) is int else None,
                "historical_search_limit": config.get("search_limit"),
                "previous_queries": previous_queries.copy(), "seen_document_ids": list(seen),
                "hits": hits, "ok": result.get("ok") is True,
                "error_code": error.get("code") if isinstance(error, dict) else None,
                "duration_seconds": action.get("duration_seconds"),
            }
            if valid:
                previous_queries.extend(queries)
            seen.update(dict.fromkeys(hit["doc_id"] for hit in hits))


def export_replay(sources, destination):
    destination = Path(destination)
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    stats = {}
    provenance = []
    with TemporaryDirectory(prefix=".replay-", dir=destination.parent) as tmp:
        staged = Path(tmp) / "dataset"
        staged.mkdir()
        rows_path = staged / "search_calls.jsonl"
        with rows_path.open("w", encoding="utf-8") as rows:
            for index, (panel, directory) in enumerate(sources):
                directory = Path(directory)
                paths = sorted(directory.rglob("*.json"))
                if not paths:
                    raise ValueError(f"В каталоге нет эпизодов: {directory}")
                count = Counter(episodes=0, episodes_with_search=0, calls=0, parsed=0, ok=0, with_hits=0)
                tree_digest = hashlib.sha256()
                for path in paths:
                    relative = path.relative_to(directory).as_posix()
                    raw = path.read_bytes()
                    tree_digest.update(_json([relative, hashlib.sha256(raw).hexdigest()]).encode() + b"\n")
                    episode = json.loads(raw)
                    count["episodes"] += 1
                    had_search = False
                    for row in replay_rows(episode, panel, f"{index}/{relative}"):
                        rows.write(_json(row) + "\n")
                        had_search = True
                        count["calls"] += 1
                        count["parsed"] += row["query_parsed"]
                        count["ok"] += row["ok"]
                        count["with_hits"] += bool(row["hits"])
                    count["episodes_with_search"] += had_search
                stats.setdefault(panel, Counter()).update(count)
                provenance.append({"index": index, "panel": panel, "path": str(directory),
                                   "sha256": tree_digest.hexdigest(), "counts": dict(count)})
        manifest = {"schema_version": 1, "purpose": "historical_diagnostic_replay",
                    "sources": provenance, "panels": stats, "rows_sha256": digest_file(rows_path)}
        (staged / "manifest.json").write_text(_json(manifest) + "\n", encoding="utf-8")
        staged.rename(destination)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", nargs=2, metavar=("PANEL", "EPISODES"), action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(_json(export_replay(args.source, args.output)["panels"]))


if __name__ == "__main__":
    main()
