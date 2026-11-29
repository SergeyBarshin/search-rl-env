"""Run the hybrid benchmark through RolloutRunner with full passage search."""

import argparse
import asyncio
import json
import re
from contextlib import AsyncExitStack
from pathlib import Path

from search_rl_env.agent import RolloutRunner
from search_rl_env.contracts import AgentTask, EpisodeConfig
from search_rl_env.contracts.types import EpisodeResult, ModelResponse, SearchHit, StopReason, Usage
from search_rl_env.search.local import SQLiteSnapshot, digest_file, joined_thread
from search_rl_env.search.server import SearchRequest, SearchStore

from evaluate_package import evaluate, load_references, score
from verify_selection import read_jsonl


class PassageSearch:
    def __init__(self, index: Path, documents: dict[str, str]):
        self.store = SearchStore(index, sealed=True)
        self.documents = documents

    async def search(self, query, *, corpus_id, corpus_revision, limit):
        request = SearchRequest(
            corpus_id=corpus_id, corpus_revision=corpus_revision, query=query, limit=limit
        )
        result = await joined_thread(self.store.search, request)
        return [
            SearchHit(doc_id=hit["doc_id"], rank=hit["rank"],
                      snippet=self.documents[hit["doc_id"]])
            for hit in result["hits"]
        ]


class ReplayProbe:
    """Exercise both tools and finish with a fixture answer in an offline check."""

    metadata = {"model": "hybrid-replay-probe", "adapter": "fixture"}

    def __init__(self, reference: dict):
        self.reference = reference

    async def complete(self, messages, **_kwargs):
        observations = [json.loads(msg["content"]) for msg in messages if msg["role"] == "tool"]
        step = len(observations)
        ref = self.reference
        search_first = "-s2a-" in ref["task_id"]
        if step == 0:
            name = "search" if search_first else "sql"
            query = ref["search_query"] if search_first else ref["sql"]
            arguments = {"query": query}
        elif step == 1:
            if search_first:
                name, query = "sql", ref["sql"]
                if ref["task_id"] == "hybrid-s2a-001":
                    hits = observations[0]["hits"]
                    passage = next(hit["snippet"] for hit in hits if hit["doc_id"] == ref["passage_path"])
                    match = re.search(r"Cup victory until (\d{4})", passage)
                    if match is None:
                        raise ValueError("The agent input lacks the year")
                    query = query.rsplit("=", 1)[0] + "=" + match.group(1)
            else:
                name = "search"
                entity = observations[0]["rows"][0][0]
                query = entity + ref["search_query"].removeprefix(ref["intermediate"])
            arguments = {"query": query}
        else:
            sql_output = observations[1] if search_first else observations[0]
            search_output = observations[0] if search_first else observations[1]
            if sql_output["rows"] != ref["expected_rows"] or sql_output["truncated"]:
                raise ValueError("The agent input differs from the expected SQL rows")
            citation = next(hit["doc_id"] for hit in search_output["hits"]
                            if hit["doc_id"] == ref["passage_path"])
            answer = ref["answer"]
            name = "finish"
            arguments = {"answer": [str(part) for part in answer] if isinstance(answer, list) else [answer],
                         "document_ids": [citation]}
        return ModelResponse(
            message={"role": "assistant", "content": None, "tool_calls": [{
                "id": f"probe-{step}", "type": "function", "function": {
                    "name": name, "arguments": json.dumps(arguments, ensure_ascii=False),
                },
            }]},
            usage=Usage(prompt_tokens=0, completion_tokens=1, total_tokens=1, cost=0.0),
            finish_reason="tool_calls",
            model=self.metadata["model"],
        )


def load_tasks(public: Path) -> tuple[dict, list[AgentTask]]:
    manifest = json.loads((public / "manifest.json").read_text(encoding="utf-8"))
    path = public / "tasks.jsonl"
    if manifest["version"] != 1 or digest_file(path) != manifest["tasks_sha256"]:
        raise ValueError("Public task manifest does not match the task list")
    tasks = [AgentTask.model_validate(row) for row in read_jsonl(path)]
    if len(tasks) != manifest["count"] or len({task.task_id for task in tasks}) != len(tasks):
        raise ValueError("Unexpected public task count or duplicate task ID")
    return manifest, tasks


def dataset(public: Path, task: AgentTask, spec: dict) -> tuple[Path, str, PassageSearch]:
    folder = Path("datasets") / task.corpus_id
    paths = [folder / name for name in ("source.sqlite", "corpus.jsonl", "search.sqlite")]
    for path in paths:
        if digest_file(public / path) != spec["assets"][str(path)]:
            raise ValueError(f"Asset hash mismatch for {path}")
    db, corpus, index = paths
    documents = {
        doc["doc_id"]: (doc.get("title", "") + "\n" + doc["text"]).lstrip("\n")
        for doc in read_jsonl(public / corpus)
    }
    search = PassageSearch(public / index, documents)
    scope = search.store.manifest
    if (
        task.corpus_id != scope["corpus_id"]
        or task.corpus_revision != scope["corpus_revision"]
        or spec["index_revision"] != scope["index_revision"]
    ):
        raise ValueError(f"Search manifest mismatch for {task.task_id}")
    return public / db, spec["assets"][str(db)], search


async def run(public: Path, output: Path, *, model=None, refs: dict | None = None) -> None:
    manifest, tasks = load_tasks(public)
    output.mkdir(parents=True, exist_ok=False)
    config = EpisodeConfig(
        max_steps=12, finish_on_last_step=True, rollout_timeout_seconds=300,
        max_tokens_per_step=2048, search_limit=10, max_snippet_chars=manifest["snippet_chars"],
        seed=42,
    )
    with (output / "episodes.jsonl").open("w", encoding="utf-8") as file:
        async with RolloutRunner(model, config=config, concurrency=1) as runner:
            for task in tasks:
                if model is not None and model.spent + model.reserved + model.reserve > model.budget + 1e-12:
                    raise RuntimeError("Model budget cannot cover the next request")
                spec = manifest["datasets"][task.corpus_id]
                path, revision, search = dataset(public, task, spec)
                db = SQLiteSnapshot(path, spec["db_id"], revision)
                try:
                    probe = ReplayProbe(refs[task.task_id]) if refs is not None else None
                    episode = await runner.run(task, model=probe, search=search, sql=db)
                finally:
                    await db.aclose()
                file.write(episode.model_dump_json() + "\n")
                file.flush()
                if model is not None and model.blocked:
                    raise RuntimeError("Model request failed or cost protection stopped the run")


def verify_scores(public: Path, private: Path, output: Path, refs: dict) -> None:
    episodes = output / "episodes.jsonl"
    scores = evaluate(public, private, episodes)
    for item in scores:
        if not item["passed"]:
            raise AssertionError(f"Probe failed: {item}")
    # Check failure modes on the real tool trace of a successfully replayed episode.
    with episodes.open(encoding="utf-8") as file:
        episode = EpisodeResult.model_validate_json(next(file))
    reference = refs[episode.task_id]
    path = public / "datasets" / episode.task.corpus_id / "corpus.jsonl"
    document = next(row["text"] for row in read_jsonl(path)
                    if row["doc_id"] == reference["passage_path"])
    searched_hits = [
        hit["doc_id"]
        for message in episode.history if message["role"] == "tool"
        for hit in json.loads(message["content"]).get("hits", [])
    ]
    wrong_id = next(doc_id for doc_id in searched_hits if doc_id != reference["passage_path"])
    trimmed_history = []
    for message in episode.history:
        if message["role"] == "tool":
            observation = json.loads(message["content"])
            for hit in observation.get("hits", []):
                if hit["doc_id"] == reference["passage_path"]:
                    hit["snippet"] = hit["snippet"][:20]
            message = {**message, "content": json.dumps(observation)}
        trimmed_history.append(message)
    negative_cases = {
        "wrong_answer": {"answer": ["wrong answer"]},
        "missing_answer": {"answer": None},
        "incomplete_answer": {"answer": episode.answer[:-1]},
        "wrong_document": {"selected_document_ids": [wrong_id]},
        "missing_document": {"selected_document_ids": []},
        "truncated_evidence": {"history": trimmed_history},
        "unfinished": {"stop_reason": StopReason.MAX_STEPS},
    }
    for name, update in negative_cases.items():
        if score(episode.model_copy(update=update), reference, document)["passed"]:
            raise AssertionError(f"Unexpected success: {name}")
    with episodes.open(encoding="utf-8") as file:
        ranked = next(
            candidate for line in file
            if (candidate := EpisodeResult.model_validate_json(line)).task_id == "hybrid-s2a-001"
        )
    ranked_reference = refs[ranked.task_id]
    ranked_document = next(row["text"] for row in read_jsonl(path)
                           if row["doc_id"] == ranked_reference["passage_path"])
    if score(ranked.model_copy(update={"answer": ["1947", "1", "-39"]}),
             ranked_reference, ranked_document)["passed"]:
        raise AssertionError("Unexpected success: wrong sign")
    names = [*negative_cases, "wrong_sign"]
    report = {"mode": "fixture_replay", "total": len(scores), "passed": len(scores),
              "evidence_visible": sum(item["evidence_seen"] for item in scores),
              "negative_checks": names, "scores": scores}
    (output / "verification.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f'{report["passed"]}/{report["total"]} passed, {len(names)} negative checks')


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--public", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--probe", action="store_true")
    mode.add_argument("--openrouter-model")
    parser.add_argument("--private", type=Path)
    parser.add_argument("--budget-usd", type=float)
    parser.add_argument("--request-reserve-usd", type=float)
    args = parser.parse_args()
    if args.probe:
        if args.private is None or args.budget_usd is not None or args.request_reserve_usd is not None:
            parser.error("--probe requires --private and uses no model budget")
        refs = load_references(args.private, args.public)
        await run(args.public, args.output, refs=refs)
        verify_scores(args.public, args.private, args.output, refs)
    else:
        if args.private is not None or args.budget_usd is None or args.request_reserve_usd is None:
            parser.error("--openrouter-model requires both budget flags and uses only --public")
        from search_rl_env.agent.auth import load_api_key
        from search_rl_env.agent.client import OpenRouterClient
        from search_rl_env.search.acceptance import ReservedBudgetModel

        async with AsyncExitStack() as stack:
            client = await stack.enter_async_context(
                OpenRouterClient(api_key=load_api_key(), model=args.openrouter_model)
            )
            model = ReservedBudgetModel(client, args.budget_usd, args.request_reserve_usd)
            await run(args.public, args.output, model=model)


if __name__ == "__main__":
    asyncio.run(main())
