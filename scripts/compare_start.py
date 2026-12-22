"""Эффект автопоиска при одинаковом промпте на серверном индексе."""
from compare_server import NAMES, ROOT, compare, save_csv
from search_rl_env.overnight.server_pair import START_ARMS


def main():
    rows, stats = compare(START_ARMS)
    dest = ROOT/'start_comparison'
    dest.mkdir(exist_ok=True)
    save_csv(dest/'cases.csv',rows)
    save_csv(dest/'paired.csv',stats)
    lines = ['# Автопоиск на едином сервере', '',
             'Слева запрос формирует агент. Справа хост сначала ищет по исходному вопросу. '
             'Одинаковый промпт, 90 с на вызов модели и 300 с на эпизод. Серверный поиск, B medium, один повтор. '
             'Ошибка даёт ноль. Судья Qwen3-32B на Browse и TRuST, Answer EM на HotpotQA. '
             'Парный бутстрэп по вопросам, 4000 повторов без поправки на множественные сравнения.',
             '', '| Корпус | Ответы | Δ п.п. [95% ДИ] | Recall | Вызовы модели | Ошибки | Два ответа, N | Качество на них |',
             '|---|---:|---:|---:|---:|---:|---:|---:|']
    for name,title in NAMES.items():
        def stat(metric,subset='all'):
            return next(s for s in stats if (s['benchmark'],s['metric'],s['subset'])==(name,metric,subset))
        q,rec,calls = stat('semantic'),stat('recall'),stat('llm_calls')
        valid = stat('semantic','completed')
        e = [sum(r[f'{arm}_status']=='error' for r in rows if r['benchmark']==name) for arm in START_ARMS]
        lines.append(f'| {title} | {q["free"]:.1%} → {q["follow"]:.1%} | '
                     f'{100*q["delta"]:+.1f} [{100*q["low"]:+.1f}, {100*q["high"]:+.1f}] | '
                     f'{rec["free"]:.1%} → {rec["follow"]:.1%} | {calls["free"]:.2f} → {calls["follow"]:.2f} | '
                     f'{e[0]} → {e[1]} | {valid["n"]} | {valid["free"]:.1%} → {valid["follow"]:.1%} |')
    lines += ['', 'Стартовый поиск расходует бюджет операций, кандидатов и символов. '
              'Отбор пар с двумя ответами может смещать оценку. Различия с прежними сериями нельзя приписать только тайм-ауту.',
              '', '[Интервалы](paired.csv) · [Трассы по вопросам](cases.csv)']
    (dest/'REPORT.md').write_text('\n'.join(lines)+'\n')


if __name__ == '__main__':
    main()
