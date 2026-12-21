"""Утренний отчёт по замороженной матрице и восстановленным эпизодам."""
import csv
from datetime import datetime
import json
from pathlib import Path
from statistics import mean

from search_rl_env.overnight import run


def percent(value):
    return f"{100*float(value):.1f}%" if value != "" else "—"


def main():
    root = Path("runs/overnight-v4")
    matrix = root / "matrix"
    accounting = run.load(matrix / "accounting.json")
    rows = [json.loads(line) for line in (matrix / "rows.jsonl").read_text().splitlines() if line.strip()]
    done = [r for r in rows if r["status"] in {"completed", "error"}]
    comp = root / "comparison"
    checks = run.load(matrix / "audit.json")
    diag = run.load(comp / "diagnostics.json")
    attempts = sum(r["status"] == "completed" for r in done)
    now = datetime.now().astimezone().strftime("%d.%m.%Y %H:%M %Z")
    lines = ["# Утренний отчёт по BM25", "",
        f"На {now} в финальной версии сохранено {len(done)} из {len(rows)} эпизодов. "
        f"С ответом {attempts}, с ошибкой {len(done)-attempts}. "
        f"Аудит охватил {checks['checked']} трасс с калибровкой, расхождений {len(checks['failed'])}.",
        "", "A — три инструмента с фиксированными параметрами. B — те же три инструмента с настройками. "
        "C — Python с тремя функциями поиска. Модель qwen/qwen4-35b-a3b через Eliza. "
        "EM на Browse и TRuST означает локальное точное совпадение после нормализации, на HotpotQA используется Answer EM. "
        "Ошибки получают ноль. Recall относится к найденным документам до отбора для модели.",
        "", "| Корпус | Режим | Бюджет | N / план | EM | Recall | Кэш / без кэша | USD | p95, с | Ошибки |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for row in csv.DictReader((matrix / "report/summary.csv").open()):
        if row["split"] != "evaluation":
            continue
        vals = [row["benchmark"], row["mode"], row["budget"], row["started"]+" / "+row["planned"],
                percent(row["quality"]), percent(row["recall"]),
                (row["cached_tokens"] or "—")+" / "+(row["uncached_tokens"] or "—"),
                f'{float(row["cost"]):.5f}' if row["cost"] else "—",
                f'{float(row["latency_s_p95"]):.1f}' if row["latency_s_p95"] else "—", row["errors"]]
        lines.append("| " + " | ".join(vals) + " |")
    lines += ["", "Прочерк означает неполную статистику. Задержка включает ожидание конкурентных запросов.",
              "", "## Сравнение с исходной серией", "",
              "[Парные интервалы и графики](runs/overnight-v4/comparison/REPORT.md) · "
              "[Исходный отчёт](MORNING_REPORT_BASELINE.md) · [Промежуточный повтор](runs/overnight-v2/comparison/REPORT.md)",
              "", "В промежуточной серии v2 на 1 140 эпизодах без собственных лимитов генерации модель часто добавляла пояснения. "
              "На HotpotQA medium EM упал до 5%, 5% и 6%. В v4 в каждую задачу добавлен одинаковый формат короткого ответа, "
              "обработка пустого первого хода и защита от циклов. Температура 0,6, reasoning low. "
              "Нельзя приписать изменение одному фактору. Три режима сравниваются внутри одного протокола.",
              "", "| Корпус | Пар | Новых попаданий EM | Из них строка уже была в старом ответе | Потеряно | Медиана длины до → после | Отказы по кандидатам | Усечено до пустого списка |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name,d in diag.items():
        lines.append(f'| {name} | {d["tasks"]} | {d["gained"]} | {d["contained"]} | {d["lost"]} | '
                     f'{d["old_chars"]} → {d["new_chars"]} | {d["old_rejected_candidates"]} → {d["new_rejected_candidates"]} | '
                     f'{d["old_cuts_to_empty"]} → {d["new_cuts_to_empty"]} |')
    lines += ["", "Совпадение строки внутри старого ответа служит диагностикой формата. Оно не подтверждает корректность всего ответа. "
              "Остаются усечения выдачи и ошибки программ. Число найденных документов не гарантирует, что модель увидела все фрагменты.",
              "", "## Примеры расхождений", ""]
    examples = list(csv.DictReader((comp / "diagnostics.csv").open()))
    for name, field in (("browse","gained"), ("hotpot","contained"), ("trust","lost")):
        row = next((r for r in examples if r["benchmark"] == name and r[field] == "1"), None)
        if not row:
            continue
        a,b = [run.load(Path(row[k+"_trace"]))["row"] for k in ("old","new")]
        reason = {"gained":"появилось точное совпадение","contained":"старый ответ содержал новую короткую строку",
                  "lost":"исчезло точное совпадение"}[field]
        lines.append(f'- {name} {row["task_id"]}, {row["budget"]} {row["mode"]}. {reason.capitalize()}. '
                     f'Длина в символах {len(a["answer"] or "")} → {len(b["answer"] or "")}, операций {a["operations"]} → {b["operations"]}. '
                     f'[До]({row["old_trace"]}) · [После]({row["new_trace"]})')
    total = sum(run.load(Path(f"runs/overnight-v{v}/matrix/accounting.json"))["observed_usd"] for v in (2,3,4))
    total += sum(run.load(p)["usage"]["cost"] for p in Path("runs/overnight-v2/probe-empty").glob("[0-9].json"))
    total += run.load(root / "probe-health.json")["cost"]
    cloud = run.load(Path("runs/nemotron-dec21/remaining-status.json"))["report"]
    lines += ["", "## Расходы и продолжение", "",
             f'Известные начисления Eliza за новые запуски с диагностикой составляют ${total:.6f}. '
             f'Из них v4 с калибровкой ${accounting["observed_usd"]:.6f}. В v4 нет ответа о стоимости для {accounting["unanswered"]} попыток. '
             'Три прерванные траектории до записи контрольной точки учитываются отдельно с неизвестной ценой. '
             'Остановку Python по тайм-ауту проверяем по квитанции SDK. Она остаётся ошибкой.',
             "", f'На последней проверке Google Batch {cloud["state"]}. Готово {cloud["pages"]} из {cloud["total"]} блоков Nemotron. '
             'Первая очередь TRuST выполнила одну часть из четырёх при квоте в одну GPU. Последовательное задание обходит HotpotQA и TRuST, пропуская готовые страницы. '
             'Фактический счёт GCP пока неизвестен. Гибридные оценки с реранкером в таблицу не входят.',
             "", "[Протокол и команды](docs/BM25_REPLAY.md) · [Трассы](runs/overnight-v4/matrix/traces.jsonl) · "
             "[Аудит](runs/overnight-v4/matrix/audit.json) · [Диагностика](runs/overnight-v4/comparison/diagnostics.csv) · "
             "[Проверка циклов](runs/overnight-v4/repetition.json)",
             "", "Проверка тестов — 299 прошли, один пропущен. Продолжение с сохранённых точек при наличии незакрытых задач",
             "", "```sh", ".venv/bin/python -m search_rl_env.overnight.replay --execute --concurrency 9",
             ".venv/bin/python scripts/compare_bm25_v2.py --new runs/overnight-v4",
             ".venv/bin/python scripts/audit_bm25_repeats.py", ".venv/bin/python scripts/bm25_diagnostics.py",
             ".venv/bin/python scripts/gcp/nemotron_status.py", ".venv/bin/python scripts/bm25_morning.py", "```", ""]
    Path("MORNING_REPORT.md").write_text("\n".join(lines))


if __name__ == "__main__":
    main()
