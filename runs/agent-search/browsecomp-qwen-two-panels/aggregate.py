"""Два отчёта со стандартными метриками по evidence и gold."""
import csv,hashlib,json
from pathlib import Path
import numpy as np
from search_rl_env.evaluation.retrieval import read_evidence
p=Path(__file__).resolve().parent
src=Path('runs/handoff/dima-full-h1/inputs/browse/input')
gold=read_evidence(p/'qrel_golds.txt')
docs=json.loads(Path('data/text-retrieval/browsecomp-plus/qwen-faiss/docids.json').read_bytes())
discount=1/np.log2(np.arange(2,12))
for panel in ('official830','glm1000'):
    out=p/panel
    summary=json.loads((out/'quality.json').read_bytes())
    summary['evidence_metrics']=summary.pop('metrics')
    summary['gold_qrels_sha256']=hashlib.sha256((p/'qrel_golds.txt').read_bytes()).hexdigest()
    summary['evidence_qrels_sha256']=hashlib.sha256((src/'qrel_evidence.txt').read_bytes()).hexdigest()
    if panel=='official830':
        with (src/'queries.tsv').open(newline='') as h: ids=[i for i,_ in csv.reader(h,delimiter='\t')]
    else:
        ids=[json.loads(line)['task_id'] for line in Path('data/agent-search/browsecomp-glm-1000-v1/search_calls.jsonl').read_bytes().splitlines()]
    ranks=np.load(out/'doc_positions.npy')
    vals=[]
    for i,ranking in zip(ids,ranks,strict=True):
        matched=np.array([docs[v] in gold[i] for v in ranking])
        vals.append([matched[:k].sum()/len(gold[i]) for k in (5,100,1000)]+[np.dot(discount,matched[:10])/discount[:min(len(gold[i]),10)].sum()])
    summary['gold_metrics']=dict(zip(('recall_5','recall_100','recall_1000','ndcg_10'),np.mean(vals,axis=0)))
    dst=Path('docs/results')/('browsecomp-qwen8b-'+panel+'.json')
    dst.write_text(json.dumps(summary,indent=2)+'\n')
