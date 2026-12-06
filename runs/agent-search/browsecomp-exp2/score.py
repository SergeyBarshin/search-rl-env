"""Оценка на документных qrels после фиксации рангов всех 100 кандидатов."""
import gzip
import hashlib
import json
import sqlite3
from pathlib import Path
import numpy as np
from search_rl_env.evaluation.retrieval import read_evidence
from search_rl_env.agent.tools import visible_agent_hits
from search_rl_env.contracts.types import AgentSearchHit

p=Path(__file__).resolve().parent
run=json.loads((p/'run.json').read_bytes())
data=Path('data/agent-search/browsecomp-glm-1000-v1')
raw=(data/'search_calls.jsonl').read_bytes()
assert hashlib.sha256(raw).hexdigest()==run['dataset_sha256']
rows=[json.loads(line) for line in raw.splitlines()]
qpath=Path('data/text-retrieval/browsecomp-plus/input/qrel_evidence.txt')
qrels=read_evidence(qpath)
pool=sqlite3.connect(p/'pool.sqlite')
corpus=sqlite3.connect('file:indexes/agent-search/browsecomp-plus.sqlite?mode=ro&immutable=1',uri=True)
rankings={i:json.loads(r) for i,r in pool.execute('SELECT i,ranks FROM pool')}
assert set(rankings)==set(range(len(rows))) and len(rows)==1000
times={}
for model,rev in run['models'].items():
    files=sorted((p/'scores'/rev).glob('*.json'))
    if len(files)!=100:continue
    latency=[]
    for page,path in enumerate(files):
        raw_input=(p/'inputs'/f'{page:03}.json.gz').read_bytes()
        scores=json.loads(path.read_bytes())
        assert scores['input_sha256']==hashlib.sha256(raw_input).hexdigest()
        assert [x['i'] for x in scores['results']]==list(range(page*10,page*10+10))
        for row in scores['results']:
            i=row['i']
            original=rankings[i]['rrf']
            values=row['scores']
            assert len(values)==len(original) and np.isfinite(values).all()
            rankings[i][model]=[c for c,s in sorted(zip(original,values),key=lambda pair:(-pair[1],pair[0]))]
            latency.append(row['seconds'])
    times[model]=dict(p50=float(np.quantile(latency,.5)),p95=float(np.quantile(latency,.95)))
series={k:[] for k in rankings[0]}
for i,row in enumerate(rows):
    gold=qrels[row['task_id']]
    lookup=list(set(rankings[i]['bm25']+rankings[i]['rrf']))
    details={k:(doc,n) for k,doc,n in corpus.execute('SELECT chunk_id,doc_id,length(text) FROM chunks WHERE chunk_id IN ('+','.join('?'*len(lookup))+')',lookup)}
    for model,order in rankings[i].items():
        docs=[details[k][0] for k in order]
        left=5000
        visible=[]
        for k in order[:5]:
            if left<=0:break
            doc,n=details[k]
            visible.append(doc)
            left-=min(n,2000,left)
        entry={}
        for label,seq in [('100',docs),('10',docs[:10]),('5',docs[:5]),('visible5',visible)]:
            found=len(gold.intersection(seq))
            entry['hit_'+label]=float(found>0)
            entry['recall_'+label]=found/len(gold)
        entry['new_visible_evidence_hit']=float(bool((gold-set(row['seen_document_ids'])).intersection(visible)))
        series[model].append(entry)
summary={m:{k:float(np.mean([r[k] for r in results])) for k in results[0]} for m,results in series.items()}
comparisons={}
for model in times:
    by_task={}
    for row,new,old in zip(rows,series[model],series['rrf'],strict=True):
        diff=by_task.setdefault(row['task_id'],np.zeros(3))
        diff += (1,new['hit_visible5']-old['hit_visible5'],new['recall_visible5']-old['recall_visible5'])
    stats=np.array(list(by_task.values()))
    rng=np.random.default_rng(42)
    bootstrap=[]
    for _ in range(5000):
        v=stats[rng.integers(len(stats),size=len(stats))].sum(axis=0)
        bootstrap.append(v[1:]/v[0])
    comparisons[model]=dict(zip(('hit_visible5','recall_visible5'),np.quantile(bootstrap,[.025,.975],axis=0).T.tolist()))
out=dict(**run,calls=len(rows),tasks=len({r['task_id'] for r in rows}),qrels_sha256=hashlib.sha256(qpath.read_bytes()).hexdigest(),metrics=summary,rerank_seconds=times,paired_delta_ci95_vs_rrf=comparisons)
(p/'quality.json.tmp').write_text(json.dumps(out,indent=2))
(p/'quality.json.tmp').replace(p/'quality.json')
print(json.dumps(summary),flush=True)
