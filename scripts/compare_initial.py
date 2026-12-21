"""Проверка автопоиска по сохранённым ответам и трассам режима B."""
import json
from pathlib import Path
from statistics import mean

from compare_three import ROOT, load_arm, paired, save_csv
from search_rl_env.overnight import judge, run

DEST = ROOT / 'initial'
LABELS = {'browse':'BrowseComp-Plus','trust':'TRuST','hotpot':'HotpotQA'}


def compare():
    old = {k:v for k,v in load_arm('rerank').items() if k[1]=='B'}
    new = load_arm('initial')
    if set(old)!=set(new) or len(new)!=200:
        raise ValueError('Ожидалось 200 пар')
    intervals, cases = [], []
    for name in LABELS:
        direct = {str(r['task_id']):r for r in judge.read(ROOT/'direct'/name/'rerank/rows.jsonl')}
        keys = sorted(k for k in old if k[0]==name)
        a,b = ({k:series[k] for k in keys} for series in (old,new))
        for k in keys:
            trace = run.load(Path(b[k]['trace']))['trace']
            initial = trace['events'][0]
            assert initial['origin']=='initial_search' and initial['kind']=='operation'
            docs = [hit['chunk_id'] for hit in initial['rows']]
            check = docs == direct[k[3]]['chunks']
            item = dict(benchmark=name,task_id=k[3],same_chunks=check,
                        initial_error=initial['error'],initial_hits=len(docs),initial_s=initial['seconds'],
                        direct_recall=direct[k[3]]['evidence']['recall_10'],
                        answered_immediately=b[k]['llm_calls']==1 and b[k]['status']=='completed',
                        initial_chars=trace['events'][1]['payload_chars'])
            for label,record in [('old',a[k]),('new',b[k])]:
                item.update({label+'_'+m:record[m] for m in
                             ('semantic','recall','shown_recall','operations','llm_calls','status','trace')})
            cases.append(item)
        for selection in ('all','completed'):
            subset = [k for k in keys if selection=='all' or a[k]['status']==b[k]['status']=='completed']
            for metric in ('semantic','recall','shown_recall','llm_calls','operations','output_chars',
                           'latency_s','cost','quality','input_tokens','rerank_candidates'):
                kk = [k for k in subset if a[k].get(metric) is not None and b[k].get(metric) is not None]
                if not kk:
                    continue
                stats = paired({k:a[k] for k in kk},{k:b[k] for k in kk},metric)
                intervals.append(dict(benchmark=name,selection=selection,metric=metric,
                                      old=mean(a[k][metric] for k in kk),new=mean(b[k][metric] for k in kk),**stats))
    return intervals,cases


def plot(intervals):
    rows = [r for r in intervals if r['selection']=='all' and r['metric'] in ('semantic','recall')]
    limit = max(10, 5 * (1 + int(max(abs(r[k]) for r in rows for k in ('low','high'))*20)))
    def x(pct):
        return 455 + 235*pct/limit
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="850" height="370" viewBox="0 0 850 370">',
           '<rect width="100%" height="100%" fill="white"/>',
           '<g font-family="sans-serif" font-size="15" fill="#183044">',
           '<text x="20" y="30" font-size="20" font-weight="bold">Изменение с автопоиском, п.п. · 95% парный интервал</text>']
    for pct in (-limit, -limit/2, 0, limit/2, limit):
        color = '#637488' if pct==0 else '#e4e9ef'
        svg.append(f'<path d="M{x(pct)} 65v285" stroke="{color}"/>'
                   f'<text x="{x(pct)}" y="56" text-anchor="middle">{pct:g}</text>')
    for i, row in enumerate(rows):
        y = 90 + 45*i
        title = LABELS[row['benchmark']]
        metric, color = ('Ответ', '#1459b4') if row['metric']=='semantic' else ('Recall', '#007660')
        low,d,high = [100*row[k] for k in ('low','delta','high')]
        svg.append(f'<text x="20" y="{y+5}">{title} · {metric}</text>'
                   f'<path d="M{x(low)} {y}H{x(high)}" stroke="{color}" stroke-width="3"/>'
                   f'<circle cx="{x(d)}" cy="{y}" r="6" fill="{color}"/>'
                   f'<text x="710" y="{y+5}">{d:+.1f} [{low:+.1f}, {high:+.1f}]</text>')
    (DEST/'delta.svg').write_text('\n'.join([*svg,'</g></svg>']))


def main():
    intervals,cases=compare()
    plot(intervals)
    save_csv(DEST/'paired.csv',intervals)
    save_csv(DEST/'cases.csv',cases)
    lines = ['# Автопоиск перед ответом агента', '',
             'Сравниваем режим B на среднем бюджете с теми же вопросами и моделью. Контроль — сохранённые '
             'эпизоды BM25 + Nemotron + Qwen3-Reranker-0.6B. В новой серии хост ищет по исходному вопросу '
             'и передаёт результат до первого хода. На старте расходуются одна операция, 25 кандидатов и символы выдачи. '
             'Агент вправе ответить сразу. В общем промпте изменена инструкция о первом поиске. '
             'Серии запускались в разное время, temperature 0,6, один повтор. '
             'На Browse и TRuST качество оценивает Qwen3-32B, на HotpotQA используем Answer EM. '
             'Ошибки агента дают ноль. Интервалы получены парным бутстрэпом по вопросам, 4000 повторов, без поправки за множественные сравнения.',
             '', '| Корпус | N | Контроль | Автопоиск | Δ, п.п. [95% ДИ] | Recall до → после | Ошибок до → после |',
             '|---|---:|---:|---:|---:|---:|---:|']
    extra=[]
    for name,title in LABELS.items():
        g=[r for r in cases if r['benchmark']==name]
        def stat(metric,subset='all'):
            return next(r for r in intervals if r['benchmark']==name and r['metric']==metric and r['selection']==subset)
        q,rec,valid=stat('semantic'),stat('recall'),stat('semantic','completed')
        err=[sum(r[v+'_status']=='error' for r in g) for v in ('old','new')]
        lines.append(f'| {title} | {q["n"]} | {q["old"]:.1%} | {q["new"]:.1%} | '
                     f'{100*q["delta"]:+.1f} [{100*q["low"]:+.1f}, {100*q["high"]:+.1f}] | '
                     f'{rec["old"]:.1%} → {rec["new"]:.1%} | {err[0]} → {err[1]} |')
        ops, calls = stat('operations'),stat('llm_calls')
        extra.append(f'| {title} | {valid["n"]} | {valid["old"]:.1%} → {valid["new"]:.1%} | '
                     f'{ops["old"]:.2f} → {ops["new"]:.2f} | {calls["old"]:.2f} → {calls["new"]:.2f} | '
                     f'{sum(r["answered_immediately"] for r in g)} / {len(g)} |')
    lines+=['','![Изменение качества и полноты поиска](delta.svg)','','## Проверка устойчивости и расхода ресурсов','',
            'Качество на парах с двумя ответами исключает отказы и может смещать оценку в сторону простых задач. '
            'Операции и запросы модели усреднены по всей панели. Мгновенный ответ означает один вызов модели.',
            '', '| Корпус | Пар с ответами | Качество на них | Операций | Вызовов модели | Ответ сразу |',
            '|---|---:|---:|---:|---:|---:|',*extra,'',
            f'Список ID стартовых фрагментов совпал с прежним прямым поиском в {sum(c["same_chunks"] for c in cases)} из {len(cases)} эпизодов. '
            f'Ошибок первого поиска — {sum(bool(c["initial_error"]) for c in cases)}. '
            'Recall учитывает все найденные за эпизод документы. Полнота по показанным фрагментам приведена отдельно в paired.csv как shown_recall.',
            '', '## Нагрузка на поиск', '',
            'Пилот BrowseComp-Plus с 8 одновременными эпизодами сохранён отдельно в `runs/three/initial-pilot8`. '
            'В 36 из 50 стартовых запросов возникла OperationalError при локальном поиске с тайм-аутом 20 с. '
            'В основной серии повторили все 50 вопросов с двумя исполнителями. Для TRuST и HotpotQA использовали по пять. '
            'Параллельность и кэш поисковых запросов влияют на задержки, поэтому сравнение времени носит справочный характер.',
            '', '[Все парные оценки](paired.csv) · [Примеры с трассами](cases.csv) · [Аудит](matrix/audit.json) · [Расходы агента](matrix/accounting.json)']
    hot = [r for r in cases if r['benchmark']=='hotpot']
    detail = ['## HotpotQA по результату первого запроса', '',
              'Группы определены после запуска. Длина вопроса и сложность могут влиять и на ошибки SQLite, '
              'и на решение ответить сразу. По таким группам нельзя установить причину изменения точности.', '',
              '| Первый поиск | N | Верно до | Верно после | Потеряно | Приобретено |',
              '|---|---:|---:|---:|---:|---:|']
    for label, group in [
        ('Успех, ответ сразу', [r for r in hot if not r['initial_error'] and r['answered_immediately']]),
        ('Успех, агент продолжил', [r for r in hot if not r['initial_error'] and not r['answered_immediately']]),
        ('Ошибка', [r for r in hot if r['initial_error']]),
    ]:
        pairs = [(r['old_semantic'],r['new_semantic']) for r in group]
        detail.append(f'| {label} | {len(group)} | {sum(a for a,b in pairs):g} | {sum(b for a,b in pairs):g} | '
                      f'{sum(a>b for a,b in pairs)} | {sum(a<b for a,b in pairs)} |')
    lines[-1:-1] = [*detail,'']
    (DEST/'REPORT.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':
    main()
