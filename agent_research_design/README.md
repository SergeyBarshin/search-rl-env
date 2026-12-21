# Пакет технического задания

Начать с DESIGN.md. Это основной design document с выбранными данными, архитектурой, протоколом экспериментов, инфраструктурой и бюджетом. IMPLEMENTATION_PLAN.md переводит решения в backlog. CODEX_START.md содержит готовое поручение для первой рабочей сессии.

## Содержимое

| Файл | Назначение |
|---|---|
| DESIGN.md | Основной документ |
| IMPLEMENTATION_PLAN.md | Приоритеты, зависимости и критерии готовности |
| CODEX_START.md | Стартовое поручение Codex |
| configs/sources.yaml | Кандидатные источники и splits |
| configs/experiment.template.yaml | Матрица методов, бюджеты и ограничения |
| configs/gcp.template.yaml | План GCP и расчёт ресурсов |
| contracts/public_task.schema.json | Структура, доступная актору |
| contracts/private_task.schema.json | Закрытые рубрики и evidence |
| contracts/run_manifest.schema.json | Минимальная структура run manifest |
| SHA256SUMS.txt | Контрольные суммы файлов пакета |

## Как использовать

Поместить пакет в отдельную папку документации существующего репозитория и передать Codex содержимое CODEX_START.md. Пути модулей и CLI из DESIGN.md являются предлагаемым интерфейсом; их следует сопоставить с проектом. Не заменять существующие настройки неподтверждёнными defaults.

YAML файлы являются шаблонами. null обозначает необходимое уточнение по реальному проекту или аккаунту. В пакете нет credentials и подтверждения уже созданных ресурсов. Перед массовым запуском нужно заполнить hashes, model IDs, provider cost cap, project и срок кредита.

JSON Schema задаёт структуру, но не доказывает корректность задачи. Отдельные validators обязаны проверять: существование всех ID, уникальность criterion/evidence IDs, ацикличность зависимостей, принадлежность всех evidence одному split, порядок span offsets, точное соответствие текста hash, тип expected для verifier, неотрицательные tolerance и допустимый набор статусов. accepted разрешён только при replay_verified или human_verified. Для run status completed проверять coverage manifest и наличие каждого обязательного артефакта.

В private schema expected имеет отдельный строгий тип для numeric, string set, SQL result, semantic и citation критериев. Реализация не исполняет произвольный код из expected. Calculation использует allowlist операторов. Сгенерированный SQL проходит read only sandbox и проверку смысла.

Файлы проверены на синтаксическую корректность YAML и JSON Schema. Это спецификация разработки; реальные импортеры, agentlab CLI, cloud provisioning и эксперименты ещё должны быть реализованы или интегрированы в репозиторий.
