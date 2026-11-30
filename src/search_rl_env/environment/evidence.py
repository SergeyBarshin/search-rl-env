"""Ранжирование публичных поисковых наблюдений без доступа к эталонам."""

import json
from collections import defaultdict

from search_rl_env.contracts.types import EpisodeStep


def trace_document_ids(trajectory: list[EpisodeStep], limit: int = 10) -> list[str]:
    scores = defaultdict(float)
    queries = set()
    for step in trajectory:
        for action in step.actions:
            if action.name != "search" or not action.result.get("ok"):
                continue
            query = " ".join(json.loads(action.arguments)["query"].casefold().split())
            if query in queries:
                continue
            queries.add(query)
            best = {}
            for hit in action.result["hits"]:
                identifier, rank = hit["doc_id"], hit["rank"]
                best[identifier] = min(best.get(identifier, rank), rank)
            for identifier, rank in best.items():
                scores[identifier] += 1 / (60 + rank)
    return sorted(scores, key=lambda identifier: (-scores[identifier], identifier))[:limit]
