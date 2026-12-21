# План реализации

Рабочий backlog для существующего репозитория. Приоритет P0 означает необходимое условие корректного эксперимента; P1 — основную реализацию статьи; P2 — расширение после пилота. Оценки трудозатрат находятся в DESIGN.md. Задачи выполняются небольшими изменениями с реальными проверками.

## Первая рабочая сессия

Изучить AGENTS.md и действующую архитектуру, найти команды baseline, model gateway, SQL/search adapters, trace формат и scorers. Создать mapping требований к фактическим компонентам. Сохранить исходные manifests. Затем реализовать минимальный локальный срез на одном доступном training мире. Большие загрузки, полный benchmark sweep и provisioning не являются первым шагом.

Если недоступен endpoint, завершить контракты, импорт и детерминированные проверки, записать точный недостающий параметр. Не подменять отсутствие реального доступа успешным mock результатом. Моки разрешены только для проверки поведения на транспортной ошибке.

## Backlog

| ID | Приоритет | Работа | Готовность |
|---|---|---|---|
| A01 | P0 | Карта существующего репозитория | У каждой способности есть путь к реальному коду или статус missing |
| A02 | P0 | Baseline provenance | Commit, configs, model IDs, данные и evaluator hashes сохранены |
| A03 | P0 | Аудит Mini Dev и dev | Различия версий и условий объяснены; гипотезы отделены от фактов |
| A04 | P0 | Аудит Recall и HyDRA | Определены ranking rule, qrels, hints и first answer policy |
| A05 | P0 | Инвентаризация final worlds | Source lineage и fingerprints готовы; teacher не получает содержимое |
| A06 | P0 | Billing и model cost preflight | Credit type/expiry, endpoint access, usage и лимиты известны |
| B01 | P1 | Контракты мира и задачи | Public/private сериализация разделена и проверена |
| B02 | P1 | BIRD importer и profiler | Одна настоящая SQLite, integrity, schema и hash воспроизводимы |
| B03 | P1 | SEC importer | Четыре компании, два отчёта, accession/CIK и raw snapshots |
| B04 | P1 | SEC curated facts | Период, единица, filing и точность подтверждены на ручной выборке |
| B05 | P1 | SEC индекс | Действующий search contract; doc/chunk IDs, provenance и truncation |
| B06 | P0 | Contamination gate | Exact и содержательные коллизии разобраны; разрешены source IDs |
| C01 | P1 | Teacher launcher | Чистый workspace, разрешённые tools, сохранённый prompt и budget |
| C02 | P1 | JSON validation | Неполные evidence и невалидные типы отвергаются с причиной |
| C03 | P1 | SQL и numeric verification | Выполнение, семантика запроса, units, ties и tolerance проверяются |
| C04 | P1 | Text verification | Span/hash, rubric alignment и blinded reviewer |
| C05 | P1 | Tool reachability | Evidence доступно через реальные ограничения actor |
| C06 | P1 | Первый dataset release | Не менее десяти реальных задач прошли ручную проверку |
| D01 | P0 | Run ledger и resume | Логический эпизод отделён от attempts, uncertainty сохраняется |
| D02 | P0 | Budget guard | Верхняя оценка резервируется до запроса; retry учитывается |
| D03 | P1 | GEPA adapter | Меняются только разрешённые строки, protected fields стабильны |
| D04 | P1 | GEPA smoke | Baseline и один кандидат прогнаны на реальных задачах |
| D05 | P1 | Skill extraction | Обобщаемые процедуры извлечены из target traces и feedback |
| D06 | P1 | Skill retrieval | Фиксированный retrieval, token cap и provenance |
| D07 | P1 | Composition | Ровно те же P star и L star, без дополнительного обучения |
| E01 | P1 | GCS ArtifactStore | Hash check, create only uploads, manifest publish last |
| E02 | P1 | Train VM plan | Один worker, 12h STOP, без eval credentials и GPU |
| E03 | P1 | Логи | Metadata в Logging, полные traces в закрытом artifact store |
| E04 | P0 | Access negative tests | Teacher не читает final, actor input не содержит rubric |
| F01 | P1 | Dataset 200 и аудит | Есть принятые/отклонённые задачи, причины и ручная выборка |
| F02 | P1 | D fit и D select | Evidence/family группы не разделены; split hash зафиксирован |
| F03 | P1 | D dev pilot | Разобраны uplift, стоимость, context pressure и ошибки |
| F04 | P1 | Freeze research plan | Primary endpoint, comparisons, seeds, cost plan и artifacts |
| F05 | P1 | Final run | Отдельный evaluator, frozen memory, фиксированный denominator |
| F06 | P1 | Analysis | Paired differences, intervals, per world/seed, расходы |
| F07 | P1 | Release package | Воспроизводятся таблицы из raw result artifacts |
| X01 | P2 | Pi Agent | Те же tools и model, отдельная replication гипотеза |
| X02 | P2 | Validated skill selection | Явный новый метод, бюджет и ablation против простой памяти |
| X03 | P2 | Второй текстовый домен | Добавляется для конкретного риска domain shift |
| X04 | P2 | Continual adaptation | Отдельный temporal protocol и разрешённый feedback |

## Зависимости и границы pull requests

PR1 включает A01–A05 и фиксирует текущее состояние. При необходимости он исправляет отдельный доказанный баг оценки, сохраняя различие старых и новых результатов.

PR2 включает B01–B02, D01–D02 и один end to end запуск SQL задачи. Контракты должны быть достаточны для последующего SEC мира, но не содержать универсальную plugin систему ради будущих неизвестных сценариев.

PR3 включает B03–B06, C01–C06 и frozen release первой партии. После него возможен первый опыт baseline против GEPA.

PR4 включает D03–D04 и первые cost curves. Он не должен одновременно менять retrieval backend, judge и actor model.

PR5 включает D05–D07 и воспроизводимый memory baseline. Результат его приёмки — корректная работа памяти, а не обязательное улучшение метрики.

PR6 включает E01–E04. Облачный план может готовиться параллельно; запуск происходит после заполнения billing/project конфигурации и принятого лимита.

PR7 включает F01–F07 и заморозку серии. X задачи остаются отдельными и не блокируют первую статью.

## Шаблон отчёта после каждого этапа

Указать выполненные изменения и соответствующие файлы; какие реальные команды были запущены; какие источники и model revisions использовались; число эпизодов и стоимость; какие инварианты проверены; наблюдаемые ограничения; следующую минимальную задачу. Если проверка не выполнялась, назвать это прямо. Не использовать слово pass для выдуманного результата.

## Условия сокращения объёма

При недостаточном бюджете сначала сохранить одну основную модель, один seed пилота и небольшое число заранее заданных настроек. Сократить число повторов и вторую модель до расширения датасета. После успешного пилота выбрать объём основной серии по фактической цене эпизода и желаемой точности.

Если SEC importer занимает больше времени, чем планировалось, завершить реальный SQL вертикальный срез и отдельно устранить XBRL ambiguity. Не заменять связанный корпус случайным соединением несвязанных таблиц и текстов.

Если baseline нестабилен, сначала разобраться с версиями, ошибками и лимитами. Увеличение числа задач не исправляет несопоставимость протоколов.

Если все методы не улучшают независимую оценку, завершить анализ отрицательного результата. Положительный uplift не является критерием корректности программной реализации.
