# Отбор двух хоккейных задач

**Результат этапа 1, 24 ноября 2026 года.** Для разработочного пилота выбраны два вопроса команды на одном снимке BIRD hockey и одном корпусе KILT. Формулировки ниже предназначены агенту. Разбор и ответы предназначены проверяющему. [План и критерии приёмки](HYBRID_TASK_PILOT.md)

## Выбранные вопросы

| Направление | Вопрос | Основание выбора |
|---|---|---|
| Поиск → SQL | According to the Toronto Arenas article, in what year was the name “Arenas” recorded to commemorate the team's 1918 Cup victory? For the NHL season starting in that year, give the Toronto Maple Leafs' rank and goal differential (goals for minus goals against). Cite the passage. | Фрагмент `14900051` даёт год 1947. В строке NHL за этот год у Toronto Maple Leafs место 1, забито 182, пропущено 143. Ответ включает год, место и разницу +39. Указание на начало сезона устраняет неоднозначность поля `year`. |
| SQL → поиск | Among NHL teams with year = 1917 and more goals against than goals for, which scored the most goals? Break ties by team name in ascending order. Give the team, its goal deficit, and the date it officially withdrew from the league. Cite the passage. | Из трёх подходящих строк лидирует Toronto Arenas с 108 заброшенными и 109 пропущенными шайбами. Дефицит равен 1. Имя определяет объект поиска, фрагмент `14900053` подтверждает 20 февраля 1919 года. Формулировка адаптирована из командного `pilot-hybrid-001`, локальный коммит `afd72c7`. |

## Сравнение с HyDRA

Из закреплённого `train_s2a.json` отобраны все 384 записи с `db_id=hockey` среди 10 480 записей. Для 260 промежуточный `key_term` буквально встречается в тексте корпуса при сравнении без учёта регистра, для 124 буквального совпадения нет. Это предварительный фильтр: отдельное число, название команды или сокращение лиги может встретиться в другом контексте. Близкие к сюжету записи проверены отдельно.

| Запись | Что выяснилось при сравнении |
|---|---|
| `train_s2a_6832` | Нужна команда, куда Дэйв Ричи перешёл в ноябре 1919 года. Единственный фрагмент с фамилией Ritchie (`14900053`) сообщает об уходе игрока, но направление перехода в нём отсутствует. Кроме того, исходный SQL для вопроса о вратаре фильтрует позицию `D`. |
| `train_s2a_5357`, `train_s2a_6172` | Вопрос связывает первый финал Кубка с участием NHL со штрафными минутами Montreal Canadiens. Источник подставляет календарный 1918 год в поле сезона. Фрагменты `14900047–14900048` описывают розыгрыш сезона 1917–18 и финал Toronto против Vancouver. Для исходной формулировки соответствие эталона нужному розыгрышу сомнительно. |

Выбранный вопрос про 1947 год даёт прямую текстовую опору для фильтра и единственную строку БД. Отбор подтверждает наличие этой пары источников. Полнота смыслового покрытия всех 384 записей не оценивалась. Обе выбранные задачи связаны с одной статьёй и входят в одну разработочную группу.

## Происхождение и распространение

- **Вопросы.** Первый составлен для этого пилота, второй переработан из собственного вопроса команды. Указать авторство команды и происхождение второй формулировки. Исходные записи HyDRA использовались для сравнения. При распространении их переработок требуются авторство Wu и соавторов, ссылка на источник и CC BY-SA 4.0, указание изменений и сохранение условий ShareAlike. [Карточка HyDRA](https://huggingface.co/datasets/Snowflake/HyDRA-Bench#license)
- **Таблицы.** Источник — BIRD train hockey в публикации IBM VAKRA, ревизия `1388b9f1aaed887a73957eba651a6c2034010476`. BIRD указывает CC BY-SA 4.0, VAKRA маркирует сборку CC BY-NC-SA 4.0. Для пакета выбран способ передачи через ссылку на точную версию и SHA-256: получатель скачивает исходный SQLite у издателя. Если впоследствии в релиз включается копия таблиц, отдельно проверить условия исходной хоккейной базы и приложить требуемые уведомления. [BIRD](https://bird-bench.github.io/) · [VAKRA](https://huggingface.co/datasets/ibm-research/VAKRA/tree/main/databases/hockey)
- **Тексты.** Авторы — участники статьи Wikipedia «Toronto Arenas», страница 237029. Снимок KILT от 2019-08-01, конвертация CoRAG `bf95d9b4b19c68420395efad7498d0ef5052ab4b`. При передаче текста сохранить ссылку на статью и историю авторства, лицензию исходного текста и указание изменений (разбиение на фрагменты и преобразование полей). Метка Apache-2.0 относится к карточке конвертации. Для воспроизведения использовать зафиксированный корпус и приложенную в проекте атрибуцию. [Статья и история](https://en.wikipedia.org/?curid=237029) · [Условия Wikimedia](https://foundation.wikimedia.org/wiki/Policy:Terms_of_Use#7._Licensing_of_Content) · [Атрибуция и карта документов](https://github.com/SergeyBarshin/search-rl-env/blob/5078c39/examples/fixtures/hydra/ATTRIBUTION.md)

## Как повторить проверку отбора

Из корня ветки плана при расположении рабочих копий в соседних каталогах:

```bash
audit_dir=$(mktemp -d)
curl -fL -o "$audit_dir/train_s2a.json" https://huggingface.co/datasets/Snowflake/HyDRA-Bench/resolve/176151eea2e171b674af961fa5d1b2b33eaa6e76/train_s2a.json
corpus=../search-rl-env-parallel-rollouts/examples/fixtures/hydra/corpus.jsonl
db=../search-rl-env/data/hydra/hockey.sqlite
shasum -a 256 "$audit_dir/train_s2a.json" "$corpus" "$db"
python3 - "$audit_dir/train_s2a.json" "$corpus" <<'PY'
import json
import sys
from pathlib import Path

rows = json.loads(Path(sys.argv[1]).read_text())
docs = [json.loads(line) for line in Path(sys.argv[2]).read_text().splitlines()]
hockey = [row for row in rows if row["db_id"] == "hockey"]
text = " ".join(doc["text"].casefold() for doc in docs)
print(len(rows), len(hockey), sum(row["key_term"].casefold() in text for row in hockey))
for row in hockey:
    if row["id"] in {"train_s2a_6832", "train_s2a_5357", "train_s2a_6172"}:
        print(row["id"], row["search_question"], row["sql_query"])
for doc in docs:
    if doc["doc_id"] in {"14900051", "14900053"}:
        print(doc["doc_id"], doc["text"])
PY
sqlite3 -readonly "$db" "SELECT rank,GF,GA,GF-GA FROM Teams WHERE lgID='NHL' AND name='Toronto Maple Leafs' AND year=1947;"
sqlite3 -readonly "$db" "SELECT name,GF,GA,GA-GF FROM Teams WHERE lgID='NHL' AND year=1917 AND GF<GA ORDER BY GF DESC,name;"
```

Ожидаемые SHA-256 по порядку: `3afb162b50ff811296990f7d1a9b8c51a6e93b68893a62594d7a78f269c0ba01`, `7b8bfe4c2ba78e63233f20e496a14038bcfb16c970716b24b99ccf20c5e39cf5`, `2987cba3921e2544fcd4603eccf5ff97b17f63103d8feb6fb908d55eb5bd9ba2`. Счётчики — `10480 384 260`. Первая SQL-строка — `1|182|143|39`. Вторая выборка начинается с `Toronto Arenas|108|109|1`. Следующий этап плана проверяет извлечение свидетельств обычным поиском и возможность решить каждый вопрос по одному источнику.
