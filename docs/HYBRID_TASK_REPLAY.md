# Сквозная проверка двух хоккейных задач

Обе задачи прошли контрольное воспроизведение на штатных Python-компонентах поиска и SQL из `perf/parallel-rollouts` (`5078c39`). Поисковые запросы сформулированы вручную. Модель и HTTP-сервис в проверке не запускались. [Вопросы и происхождение данных](HYBRID_TASK_SELECTION.md)

| Направление | Наблюдаемый результат |
|---|---|
| Поиск → SQL | Запрос `Toronto Arenas Stanley Cup victory name recorded commemorate` вернул фрагмент `14900051` первым. Из сниппета извлечён год `1947`. Он стал значением фильтра `Teams.year`. SQL вернул `[1947, 1, 182, 143, 39]` в порядке год, место, забито, пропущено, разница. |
| SQL → поиск | SQL по сезону `1917` вернул Toronto Arenas с 108 заброшенными и 109 пропущенными шайбами. Имя из первой строки использовано в запросе `Toronto Arenas officially withdrew from league`. Фрагмент `14900053` вышел первым. Из сниппета извлечена дата `1919-02-20`. |

В первой задаче текст подтверждает год нанесения названия, а таблица — место и разницу шайб. Поиск по статье не дал места или разницы за сезон 1947 года. SQL по таблице может показать статистику по разным сезонам, но не связывает конкретный год с нанесением названия на Кубок. Проверка с годом `1918` для Toronto Maple Leafs вернула пустой результат.

Во второй задаче SQL определяет команду и дефицит. В сниппете видны имя и дата, поэтому поиск может подсказать команду. Для полного ответа всё равно требуется проверить её по условию отбора и получить дефицит из БД. Дата выхода подтверждена текстом. Среди строк, прошедших фильтр SQL, также есть Ottawa Senators и Montreal Wanderers. При разбиении оба вопроса остаются в одной группе источников, поскольку используют одну статью.

## Воспроизведение

Из корня ветки Сергея, при наличии соседней рабочей копии `search-rl-env` со снимком `data/hydra/hockey.sqlite`. Используй Python с зависимостями этой ветки, включая `aiohttp`. Команда строит временный BM25-индекс, проверяет хеши входов и печатает обе цепочки.

```bash
PYTHONPATH=src python - <<'PY'
import asyncio
import json
import re
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory

from search_rl_env.search.local import SQLiteSnapshot, digest_file
from search_rl_env.search.server import SearchRequest, SearchStore, build_snapshot

CORPUS_ID = "hydra-a2s4-kilt-pilot"
CORPUS_REVISION = "0e81c7feb7aa37e121f1b7882f369d96ec3b725c734c190f6cade2d79e2ff72b"
DB_HASH = "2987cba3921e2544fcd4603eccf5ff97b17f63103d8feb6fb908d55eb5bd9ba2"


def search(store, query):
    hits = store.search(SearchRequest(
        corpus_id=CORPUS_ID, corpus_revision=CORPUS_REVISION, query=query
    ))["hits"]
    print(json.dumps({"search": query, "hits": hits}, ensure_ascii=False))
    return hits[0]


async def query(db, statement):
    result = await db.query(statement)
    print(json.dumps({"sql": statement, "result": result.model_dump()}, ensure_ascii=False))
    assert not result.truncated
    return result.rows


async def main():
    corpus = Path("examples/fixtures/hydra/corpus.jsonl")
    assert digest_file(corpus) == "7b8bfe4c2ba78e63233f20e496a14038bcfb16c970716b24b99ccf20c5e39cf5"
    db = SQLiteSnapshot(Path("../search-rl-env/data/hydra/hockey.sqlite"), "hockey", DB_HASH)
    try:
        with TemporaryDirectory() as directory:
            index = Path(directory) / "search.sqlite"
            build_snapshot(corpus, index, CORPUS_ID, CORPUS_REVISION)
            store = SearchStore(index)
            hit = search(store, "Toronto Arenas Stanley Cup victory name recorded commemorate")
            year_match = re.search(r"Cup victory until (\d{4})", hit["snippet"])
            assert year_match is not None and hit["doc_id"] == "14900051"
            year = int(year_match.group(1))
            statement = (
                "SELECT year, rank, GF, GA, GF-GA FROM Teams "
                "WHERE lgID='NHL' AND name='Toronto Maple Leafs' AND year="
            )
            assert await query(db, statement + str(year)) == [[1947, 1, 182, 143, 39]]
            assert await query(db, statement + "1918") == []

            rows = await query(
                db, "SELECT name, GF, GA, GA-GF FROM Teams "
                "WHERE lgID='NHL' AND year=1917 AND GF<GA ORDER BY GF DESC, name"
            )
            name, _, _, deficit = rows[0]
            hit = search(store, f"{name} officially withdrew from league")
            date_match = re.search(r"withdrew from the league on ([A-Za-z]+ \d{1,2}, \d{4})", hit["snippet"])
            assert date_match is not None and hit["doc_id"] == "14900053"
            date = datetime.strptime(date_match.group(1), "%B %d, %Y").date().isoformat()
            assert (name, deficit, date) == ("Toronto Arenas", 1, "1919-02-20")
            print(f"{name}, {deficit}, {date}")
    finally:
        await db.aclose()


asyncio.run(main())
PY
```
