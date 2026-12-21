"""Анализ устойчивости на совпадающих тройках и разбор ошибок инфраструктуры."""
from collections import Counter
import json
from pathlib import Path
from statistics import mean

from compare_three import ARMS, ROOT, load_arm, save_csv, paired


def main():
    data = {a:load_arm(a) for a in ARMS}
    shared = set.intersection(*(set(d) for d in data.values()))
    dest = ROOT/'comparison'
    groups = sorted({k[:2] for k in shared})
    rows, counts = [], []
    for bench,mode in groups:
        keys = [k for k in sorted(shared) if k[:2] == (bench,mode)]
        graded = [k for k in keys if all(d[k]['semantic'] is not None for d in data.values())]
        clean = [k for k in graded if all(d[k]['status']=='completed' for d in data.values())]
        for arm,d in data.items():
            c = Counter()
            for k in keys:
                r = d[k]
                trace = json.loads(Path(r['trace']).read_text())['trace']
                c['rollout_timeout'] += r.get('error') == 'rollout_timeout'
                c['model_timeout'] += sum(e.get('error')=='model_timeout' for e in trace['calls'])
                c['search_errors'] += sum(bool(e.get('error')) and e['kind']=='operation'
                                          and e['name']=='search_corpus' for e in trace['events'])
                c['remote_errors'] += bool(trace.get('remote_error'))
                c['unknown_prices'] += sum(e.get('raw',{}).get('cost') is None for e in trace['calls'])
                c['rerank_candidates'] += r['rerank_candidates']
                c['searches'] += sum(e['kind']=='operation' and e['name']=='search_corpus' for e in trace['events'])
                c['remote_cached'] += sum(e['cache'] for e in trace.get('remote_calls',[]))
            counts.append(dict(benchmark=bench,mode=mode,arm=arm,n=len(keys),**c))
        for label,subset in [('graded',graded),('complete',clean)]:
            if not subset:
                continue
            small = {a:{k:d[k] for k in subset} for a,d in data.items()}
            row = dict(benchmark=bench,mode=mode,selection=label,n=len(subset))
            for arm,d in small.items():
                row[arm] = mean(r['semantic'] for r in d.values())
            for a,b in [('bm25','hybrid'),('hybrid','rerank'),('bm25','rerank')]:
                est=paired(small[a],small[b],'semantic')
                row.update({a+'_'+b+'_'+s:est[s] for s in ('delta','low','high')})
            rows.append(row)
    save_csv(dest/'sensitivity.csv',rows)
    save_csv(dest/'failures.csv',counts)
    lines = ['# Устойчивость оценки к ошибкам', '',
             'Основная оценка учитывает ошибку агента как ноль. Проверка на тройках с ответами во всех сериях '
             'показывает чувствительность к тайм-аутам и другим отказам. Это условная выборка, '
             'из которой могут чаще выпадать сложные вопросы. В обеих выборках учитываются только разобранные оценки.',
             '', '| Корпус | Режим | Подвыборка | N | BM25 | Гибрид | Гибрид + реранкер | Δ к BM25, п.п. [95% ДИ] |',
             '|---|---|---|---:|---:|---:|---:|---:|']
    for r in rows:
        scores=' | '.join(f'{r[a]*100:.1f}%' for a in ARMS)
        effect,lo,hi = [r['bm25_rerank_'+s]*100 for s in ('delta','low','high')]
        label='Все оценки' if r['selection']=='graded' else 'Три ответа'
        lines.append(f'| {r["benchmark"]} | {r["mode"]} | {label} | {r["n"]} | {scores} | {effect:+.1f} [{lo:+.1f}, {hi:+.1f}] |')
    lines.extend(['','[Подробные сравнения](sensitivity.csv) · [Ошибки по этапам](failures.csv)',
                  '', 'Парный бутстрэп по вопросам, 4000 повторов. Интервалы без поправки на множественные сравнения.'])
    (dest/'SENSITIVITY.md').write_text('\n'.join(lines)+'\n')


if __name__ == '__main__':
    main()
