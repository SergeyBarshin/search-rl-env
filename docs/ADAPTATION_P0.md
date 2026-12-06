# Аудит адаптации от 1 декабря 2026 года

[Статический исполнитель](RUNTIME_OPTIMIZER.md#приёмка-статического-исполнителя) работает через OpenAI Agents SDK. В чистом окружении с `.[dev,environments]` пакет Verifiers отсутствует, прошёл 231 тест. Синтетический SQL + RAG пример выполнил поиск, SQL и завершился текстовым ответом. Сняты устаревшие упоминания Verifiers в интерфейсе запуска.

## Сохранённые оценки статического H1

Итоговые показатели пяти панелей для трёх моделей собраны вместе с покрытием и путями к исходным артефактам. [Сводка H1](EXPERIMENTS.md#сводка-статического-baseline-h1).

- **Единица гибридного зачёта.** Знаменатель равен 100 отдельным задачам в каждом прогоне. Числитель считает эпизоды, которые прошли строгую проверку ответа и ссылки. Поэтому четыре метода на двух моделях, с этой панелью и тремя публичными наборами, дают 39 928 эпизодов. Mini-Dev в эту сумму не входит.
- **BIRD Mini-Dev.** Релиз 1024 в [протоколе проекта](EXPERIMENTS.md#приёмка-text-to-sql) закреплён ревизией `5b256b5a9c17478f06ed6912612e9a14d17065c8`. Авторы отдельно объявили обновление от 28 октября 2026 года. Манифесты H1 фиксируют хеши вопросов, эталонов и SQLite. У H1 Mini-Dev и dev совпадают все 11 идентификаторов БД, но 5 бинарных снимков различаются. Сравнение EX двух панелей само по себе не устанавливает причину разрыва. Для атрибуции нужны сопоставимые вопросы, снимки, настройки исполнения и проверка версии аннотаций по хешам. [Релиз и история Mini-Dev](https://github.com/bird-bench/mini_dev#update-2026-10-28).
- **BrowseComp-Plus.** Метрика H1 берёт первые десять `selected_document_ids` из сохранённого эпизода и считает долю покрытых положительных qrels. `trace_recall_at_10` строит отдельный порядок по выдачам успешных поисков, а `observed_evidence_recall` использует все показанные документы. Точность финального ответа измеряется отдельным оценщиком. [Код метрик](../src/search_rl_env/evaluation/retrieval.py) · [Протокол проекта](EXPERIMENTS.md#recall10-по-публичной-траектории) · [Официальное оценивание](https://github.com/texttron/BrowseComp-Plus#-evaluation).

## BIRD Train и разделение данных

Все восемь предложенных имён БД присутствуют в каталоге закреплённой ревизии зеркала BIRD Train. Сверка идентификаторов с манифестами BIRD dev, Mini-Dev и HyDRA дала пустое пересечение для этих восьми кандидатов. У самих трёх панелей одинаковый список из 11 БД. Сверка происхождения данных и содержательных пересечений ещё нужна перед приёмкой обучающих миров. [Каталог зеркала](https://huggingface.co/datasets/prem-research/birdbench/tree/4d033eb86e648b20a6cad11fe1c51b46cc0e185d/train/train_databases).

`craftbeer.sqlite` получен из этого зеркала. Официальный ZIP весит 8,92 ГБ и содержит вложенный сжатый ZIP баз. Побайтовое соответствие зеркала официальному снимку и оригинальные CSV описаний пока не подтверждены. `PRAGMA integrity_check` вернул `ok`. В снимке 2410 записей `beers` и 558 записей `breweries`. Из зеркала скачан только SQLite, оригинальная разметка BIRD Train не использовалась. [Официальный BIRD Train](https://bird-bench.oss-cn-beijing.aliyuncs.com/train.zip) · [Закреплённый файл SQLite](https://huggingface.co/datasets/prem-research/birdbench/blob/4d033eb86e648b20a6cad11fe1c51b46cc0e185d/train/train_databases/craftbeer/craftbeer.sqlite).

В каталоге CTU Relational опубликован `CraftBeer` с теми же таблицами и числом записей. CTU указывает data.world как исходный источник. Совпадение структуры и размеров даёт кандидата для сверки происхождения по содержимому. [CTU Relational CraftBeer](https://relational.fel.cvut.cz/dataset/CraftBeer).

## Воспроизводимая проверка на craftbeer

[Сценарий](../examples/run_craftbeer_smoke.py) прогоняет 10 вручную составленных вопросов через `AgentTask`, `RolloutRunner` и read-only `SQLiteSnapshot`. Сценарная модель вызывает SQL и формирует ответ из результата инструмента. Оценщик загружает отдельный файл эталонов после сохранения эпизодов. Ответы дополнительно пересчитаны по строкам SQLite в Python. Результат в чистом окружении — **10/10** с одним SQL-вызовом на эпизод. Это проверка исполнения и оценщика на реальных данных с заранее заданными SQL. Качество самостоятельного решения требует отдельного прогона модели.

```bash
mkdir -p data/bird/adaptation/craftbeer
curl -fL 'https://huggingface.co/datasets/prem-research/birdbench/resolve/4d033eb86e648b20a6cad11fe1c51b46cc0e185d/train/train_databases/craftbeer/craftbeer.sqlite' \
  -o data/bird/adaptation/craftbeer/craftbeer.sqlite
.venv/bin/python -u examples/run_craftbeer_smoke.py \
  --db data/bird/adaptation/craftbeer/craftbeer.sqlite \
  --output runs/adaptation-p0/craftbeer-replay
```

Повтор с тем же каталогом пропускает завершённые логические эпизоды. SQLite ledger сохраняет отдельные идентификаторы попыток, исход эпизода и usage. После прерывания оставшаяся попытка помечается `uncertain`. Повтор в этом сценарии выполняет только локальный SQL replay. Сценарные траектории содержат эталонный SQL и хранятся в `private/episodes/`. `evaluation.json` предназначен для оценщика.

Экспорт использует дополнительную зависимость `.[adaptation]` и три схемы из пакета. В каталоге публикации `public/` хранит манифест мира и вопросы, `private/` — рубрики, свидетельства, траектории и ledger. Манифест завершения записывается последним. Задачи получают статус `candidate` до завершения аудита происхождения мира.

```bash
uv pip install --python .venv/bin/python -e '.[adaptation]'
.venv/bin/python -u examples/export_craftbeer_slice.py \
  --db data/bird/adaptation/craftbeer/craftbeer.sqlite \
  --replay runs/adaptation-p0/craftbeer-replay \
  --output runs/adaptation-p0/craftbeer-export
```

## Карта компонентов

| Возможность | Действующий компонент |
|---|---|
| Исполнение, лимиты и действия акторов | [Agents SDK](../src/search_rl_env/agent/sdk.py) · [Инструменты](../src/search_rl_env/agent/tools.py) · [Runner](../src/search_rl_env/agent/runner.py) |
| Вызовы модели и резерв расходов | [Клиенты Chat Completions и OpenRouter](../src/search_rl_env/agent/client.py) · [Резервирующая обёртка приёмки](../src/search_rl_env/search/acceptance.py) |
| Локальная SQLite и индекс | [SQLiteSnapshot и локальные источники](../src/search_rl_env/search/local.py) · [Гибридный бэкенд](../src/search_rl_env/search/hybrid.py) |
| Публичный вход и формат траекторий | [AgentTask и EpisodeResult](../src/search_rl_env/contracts/types.py) · [Сохранение эпизода](../src/search_rl_env/agent/loop.py) |
| Оценка | [BrowseComp-Plus](../src/search_rl_env/evaluation/retrieval.py) · [HyDRA](../src/search_rl_env/evaluation/hydra.py) · [Точный ответ локальной задачи](../src/search_rl_env/environment/rewards.py) |
| Оценка BIRD H1 и происхождение серии | `runs/glm-full-20261130/runner/bench.py` и исходные манифесты H0/H1. SQL из финального `answer[0]` выполняется на снимке задачи. Сравнение множеств строк игнорирует порядок и дубликаты. Неверный SQL получает ноль, ошибка эталона оставляет задачу без оценки до проверки. |

В HyDRA H1 актору передаётся `final_question` и описание источников. Приватный `final_answer` читает судья после сохранения ответа. Декомпозиция, gold SQL и ответы промежуточных шагов в актор не передаются. При отсутствии финального ответа ставится ноль без вызова судьи. Инфраструктурная ошибка сохраняется как отсутствие оценки. Повтор невалидного судейского вердикта относится к тому же `episode_id`. [Рубрика и правила](../src/search_rl_env/evaluation/hydra.py).

Исходные манифесты H0/H1 и оценщики оставлены на месте. Контрольные суммы локальной сверки сохранены в `runs/adaptation-p0/baseline-provenance.sha256`. По архивному H1 основной actor — `z-ai/glm-5.3-flash` через Eliza → OpenRouter → Relace FP4 с reasoning `low`; запросы для проверки текущего доступа не отправлялись.

## Инфраструктура пилота

Планируем одну `e2-standard-4` в `us-central1`, 100 GiB `pd-balanced` и GCS Standard для снимков и артефактов. SQLite открывается с локального диска. Лимит одного включения VM — 12 часов с действием `STOP`. Оценочные индексы остаются на существующем сервере. План из пакета оценивает 400 часов VM, 100 GiB диска, средние 100 GiB в GCS и 50 GiB исходящего трафика в **$104,61** за три месяца. На инфраструктуру предусмотрено $110, на расширение $40 и $150 в резерве. Модельные вызовы требуют отдельного лимита. [Шаблон GCP](../agent_research_design/configs/gcp.template.yaml) · [Остановка VM](https://docs.cloud.google.com/compute/docs/instances/limit-vm-runtime).

Перед запуском нужны ID проекта, выбранная зона, подтверждённые тип и срок действия кредита, а также отдельный лимит провайдера. Уведомления Billing отслеживают расход. Остановку вычислений обеспечивает лимит VM. Облачные ресурсы не создавались. [Условия кредита](https://docs.cloud.google.com/free/docs/free-cloud-features).

## Что остаётся до адаптации

Пакет найден в `agent_research_design`, его SHA-256 проверены. Модельный baseline на адаптационных задачах и GEPA ещё не запускались. Подтверждение происхождения тренировочного снимка и анализ пересечений по содержанию и исходным источникам остаются открытыми. Существующий [проектный протокол](RUNTIME_OPTIMIZER.md#обновление-между-запросами) отбирает изменения по внутренней критике. В этой постановке оценки независимого оценщика, включая статусы по закрытой рубрике, остаются в оценочном контуре. Пилот оптимизатора на основе таких статусов потребовал бы отдельного явно заявленного протокола. [Границы оценки](EXPERIMENTS.md#поток-и-закрытый-тест).
