"""Синхронный адаптер к снимку LocalAgentSearch, без скрытых запросов к моделям."""
import re
from contextlib import closing
from time import monotonic

from search_rl_env.search.agent_search import LocalAgentSearch


class Backend:
    defaults = dict(top_k=10, chars=900, candidates=25)
    ranges = dict(top_k=(1, 10), chars=(128, 1800), candidates=(10, 100))

    def __init__(self, path, defaults=None):
        self.index = LocalAgentSearch(path)
        self.manifest = self.index.manifest
        self.defaults = {**self.defaults, **(defaults or {})}

    def search(self, query, *, top_k, chars, candidates):
        terms = list(dict.fromkeys(re.findall(r"[^\W_]+", query.casefold())))[:32]
        if not terms:
            return []
        expression = " OR ".join(f'"{term}"' for term in terms)
        deadline = monotonic() + 20
        seen, rows = set(), []
        with closing(self.index._connect()) as db:
            db.set_progress_handler(lambda: int(monotonic() > deadline), 50000)
            # FTS5 сортирует rank без чтения текста каждого проигравшего чанка.
            # При равенстве на границе используем полный порядок исходного backend.
            ranked = db.execute("""
                SELECT rowid, rank FROM chunk_fts WHERE chunk_fts MATCH ? ORDER BY rank LIMIT ?
            """, (expression, candidates+1)).fetchall()
            if not ranked:
                return []
            if len(ranked)>candidates and ranked[-1][1] == ranked[-2][1]:
                ranked = db.execute("""
                    SELECT chunks.rowid, bm25(chunk_fts) AS score FROM chunk_fts
                    JOIN chunks ON chunks.rowid=chunk_fts.rowid WHERE chunk_fts MATCH ?
                    ORDER BY score, chunk_id LIMIT ?
                """, (expression, candidates)).fetchall()
            scores = dict(ranked[:candidates])
            marks = ",".join("?" for _ in scores)
            hits = db.execute(f"""
                SELECT rowid, chunk_id, doc_id, title, start_char, text FROM chunks WHERE rowid IN ({marks})
            """, list(scores))
            result = [row[1:] for row in sorted(hits, key=lambda x:(scores[x[0]], x[1]))]
            for chunk, doc, title, offset, text in result:
                if doc not in seen:
                    seen.add(doc)
                    rows.append(dict(chunk_id=chunk, document_id=doc, title=title, offset=offset,
                                     rank=len(rows)+1, text=text[:chars]))
                    if len(rows) == top_k:
                        break
        return rows

    def open(self, document_id, offset, *, chars):
        text = self.index._document(document_id)
        if not 0 <= offset <= len(text):
            raise ValueError("Offset")
        end = min(offset+chars, len(text))
        return [dict(document_id=document_id, chunk_id=None, rank=1, offset=offset,
                     text=text[offset:end], next_offset=end if end < len(text) else None)]

    def find(self, document_ids, query, *, top_k, chars):
        if not query.strip() or len(query) > chars:
            return []
        rows = []
        for doc in dict.fromkeys(document_ids):
            text = self.index._document(doc)
            for match in re.finditer(re.escape(query), text, flags=re.I):
                start = max(0, match.start() - (chars-len(query))//2)
                rows.append(dict(document_id=doc, chunk_id=None, rank=len(rows)+1,
                                 offset=start, match_offset=match.start(), text=text[start:start+chars]))
                if len(rows) >= top_k:
                    return rows
        return rows
