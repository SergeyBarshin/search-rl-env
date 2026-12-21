"""Состояние одного многораундового поиска и выбор переносимых свидетельств."""

import json
from collections import defaultdict

from pydantic import ValidationError

from search_rl_env.environment.evidence import search_query_key

from .tools import SaveRoundArguments, invalid_action


class EvidenceRanking:
    """Сохраняет исходный поиск и позиции из уникальных запросов."""

    def __init__(self):
        self.rankings = {}
        self.snippets = {}

    def remember(self, query, hits):
        key = search_query_key(query)
        if key not in self.rankings:
            self.rankings[key] = {hit.doc_id: hit.rank for hit in reversed(hits)}
            self.snippets.update((hit.doc_id, hit.snippet) for hit in hits)

    @staticmethod
    def parse_answer(content, visible):
        lines = content.splitlines()
        prefix = "EVIDENCE_IDS:"
        if not lines[-1].startswith(prefix):
            return content, []
        answer = "\n".join(lines[:-1]).strip()
        try:
            ids = json.loads(lines[-1][len(prefix):])
        except ValueError:
            return answer, []
        if not isinstance(ids, list) or len(ids) > 10 or any(
            not isinstance(identifier, str) or identifier not in visible for identifier in ids
        ):
            return answer, []
        return answer, list(dict.fromkeys(ids))

    def top_ids(self, limit=10):
        scores = defaultdict(float)
        for index, ranks in enumerate(self.rankings.values()):
            weight = 2 if index == 0 else 1
            for identifier, rank in ranks.items():
                scores[identifier] += weight / (60 + rank)
        return sorted(scores, key=lambda identifier: (-scores[identifier], identifier))[:limit]


class RetrievalRounds:
    def __init__(self, config):
        self.config = config
        self.number = 1
        self.turns = 0
        self.visible = {}
        self.checkpoint: SaveRoundArguments | None = None

    def can_search(self, messages):
        approximate_tokens = (len(json.dumps(messages, ensure_ascii=False).encode()) + 3) // 4
        return (approximate_tokens < self.config.context_tokens * self.config.search_lock_ratio
                and self.turns < self.config.max_turns)

    def tools_for_turn(self, messages, *, final_turn, legacy_finish):
        names = {"finish"} if legacy_finish else set()
        if final_turn:
            return names
        if self.can_search(messages):
            names.add("search")
        if self.number < self.config.max_rounds and self.visible:
            names.add("save_and_advance")
        return names

    def remember_hits(self, result):
        for hit in result.get("hits", []):
            self.visible[hit["doc_id"]] = hit["snippet"]

    def save(self, arguments, state):
        try:
            checkpoint = SaveRoundArguments.model_validate_json(arguments)
        except ValidationError:
            return invalid_action(state, "invalid_arguments", "Provide evidence IDs, summary, unresolved and next_goal.")
        ids = list(dict.fromkeys(checkpoint.document_ids))
        if any(doc_id not in self.visible for doc_id in ids):
            return invalid_action(state, "unknown_document", "Only evidence visible in this round may be carried forward.")
        self.checkpoint = checkpoint.model_copy(update={"document_ids": ids})
        return {"ok": True, "saved_document_ids": ids}

    def advance(self):
        checkpoint = self.checkpoint
        self.checkpoint = None
        self.number += 1
        self.turns = 0
        self.visible = {doc_id: self.visible[doc_id] for doc_id in checkpoint.document_ids}
        return {"role": "user", "content": json.dumps({
            "retrieval_round": self.number,
            "saved_evidence": [{"doc_id": doc_id, "snippet": snippet} for doc_id, snippet in self.visible.items()],
            "summary": checkpoint.summary, "unresolved": checkpoint.unresolved, "next_goal": checkpoint.next_goal,
        }, ensure_ascii=False)}
