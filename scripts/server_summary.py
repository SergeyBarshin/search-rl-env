"""Проверка итоговых трасс и визуализация интервалов для трёх серверных сравнений."""
import csv
import math
import json

from compare_three import ROOT

ARMS = ('server_free','server_follow','server_plain','server_auto','held_bm25','held_rerank')
LABELS = {'trust':'TRuST','hotpot':'HotpotQA','browse':'BrowseComp-Plus','overall':'Оба корпуса'}


def read(path):
    return json.loads(path.read_text())


def accounting():
    counts = dict(observed_agent_usd=0.,unpriced_attempts=0,checked=0,errors=0,late=0,late_correct=0)
    for arm in ARMS:
        folder = ROOT/arm/'matrix'
        audit = read(folder/'audit.json')
        if audit['failed'] or audit['checked'] != (202 if arm.startswith('held_') else 203):
            raise ValueError(f'Аудит {arm}')
        info = read(folder/'accounting.json')
        counts['observed_agent_usd'] += info['observed_usd']
        counts['unpriced_attempts'] += info['unpriced']+info['unanswered']
        counts['checked'] += audit['checked']
        with (ROOT/'judge'/arm/'rows.jsonl').open() as stream:
            verdicts = {r['trace']:r['quality'] for r in map(json.loads,stream)}
        with (folder/'rows.jsonl').open() as stream:
            for r in map(json.loads,stream):
                if r['split']!='evaluation':
                    continue
                q = verdicts.pop(r['trace'])
                if q is None:
                    raise ValueError('Не все ответы оценены')
                counts['errors'] += int(r['status']=='error')
                if r['status']=='completed' and r['latency_s']>180:
                    counts['late'] += 1
                    counts['late_correct'] += int(q)
        if verdicts:
            raise ValueError('Лишние вердикты')
    costs = {arm: read(ROOT/'judge'/arm/'manifest.json')['accounting_all_arms']['observed_usd']
             for arm in (*ARMS,'initial')}
    counts['observed_judge_usd'] = max(costs.values())-costs['initial']
    counts['observed_usd'] = counts['observed_agent_usd']+counts['observed_judge_usd']
    (ROOT/'server_costs.json').write_text(json.dumps(counts,indent=2)+'\n')
    print(counts)


def chart():
    rows = []
    for folder,label in [('start','Автопоиск вместо первого запроса агента'),
                         ('server','Обязательное действие после автопоиска'),
                         ('holdout','Гибрид с реранкером вместо BM25 · новые вопросы')]:
        with (ROOT/(folder+'_comparison')/'paired.csv').open() as stream:
            data = [r for r in csv.DictReader(stream) if r['metric']=='semantic' and r.get('subset','all')=='all']
        if len(data)!=3:
            raise ValueError(folder)
        for i,r in enumerate(data):
            rows.append((label if not i else '',LABELS[r['benchmark']],*(float(r[k])*100 for k in ('delta','low','high'))))
    cap = 5*math.ceil(max(abs(v) for row in rows for v in row[3:])/5)
    def x(v):
        return 490+215*v/cap
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="950" height="640" viewBox="0 0 950 640">',
           '<rect width="100%" height="100%" fill="white"/>',
           '<g fill="#183044" font-family="sans-serif" font-size="16">',
           '<text x="24" y="35" font-size="23" font-weight="bold">Изменение точности ответов, п.п. · 95% интервалы</text>']
    for tick in [-cap,-cap/2,0,cap/2,cap]:
        svg.append(f'<text x="{x(tick)}" y="64" text-anchor="middle">{tick:g}</text>')
    for i,(label,name,d,lo,hi) in enumerate(rows):
        y = 130+i*42+(i//3)*54
        if label:
            svg.append(f'<text x="24" y="{y-35}" font-weight="bold">{label}</text>')
            for tick in [-cap,-cap/2,0,cap/2,cap]:
                color = '#6e8198' if tick==0 else '#e0e5ec'
                svg.append(f'<path d="M{x(tick)} {y-20}v123" stroke="{color}"/>')
        color = ['#155aaa','#7e428d','#006c5f'][i//3]
        svg.append(f'<text x="24" y="{y+5}">{name}</text>'
                   f'<path d="M{x(lo)} {y}H{x(hi)}" stroke="{color}" stroke-width="3"/>'
                   f'<circle cx="{x(d)}" cy="{y}" r="6" fill="{color}"/>'
                   f'<text x="742" y="{y+5}">{d:+.1f} [{lo:+.1f}, {hi:+.1f}]</text>')
    svg.append('<text x="24" y="620" font-size="14">Первые два сравнения исследовательские. Основная оценка последнего сравнения — оба корпуса вместе.</text>')
    (ROOT/'server_delta.svg').write_text('\n'.join([*svg,'</g></svg>']))


if __name__ == '__main__':
    accounting()
    chart()
