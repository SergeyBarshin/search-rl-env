import csv,json,sqlite3,time,hashlib
from pathlib import Path
import numpy as np
from search_rl_env.evaluation.retrieval import read_evidence
p=Path(__file__).resolve().parent
src=Path('runs/handoff/dima-full-h1/inputs/browse/input')
with (src/'queries.tsv').open(newline='') as h: rows=list(csv.reader(h,delimiter='\t'))
gold=read_evidence(src/'qrel_evidence.txt')
lex=sqlite3.connect(p/'lexical.sqlite'); corpus=sqlite3.connect('file:indexes/agent-search/browsecomp-plus.sqlite?mode=ro',uri=True)
while lex.execute('SELECT count(*) FROM lex').fetchone()[0]!=len(rows):time.sleep(30)
entries=[]
for i,encoded in lex.execute('SELECT i,ids FROM lex ORDER BY i'):
 ids=json.loads(encoded)
 details=dict(corpus.execute('SELECT chunk_id,doc_id FROM chunks WHERE chunk_id IN ('+','.join('?'*len(ids))+')',ids))
 docs=[details[k] for k in ids];g=gold[rows[i][0]]; entry={}
 for k in (5,10,100):
    n=len(g.intersection(docs[:k]));entry['hit_'+str(k)]=int(n>0);entry['recall_'+str(k)]=n/len(g)
 entries.append(entry)
r=dict(panel='official830',unit='chunk',model='SQLite FTS5 BM25',questions=len(rows),dataset_sha256=hashlib.sha256((src/'queries.tsv').read_bytes()).hexdigest(),evidence_metrics={k:float(np.mean([r[k] for r in entries])) for k in entries[0]})
Path('docs/results/browsecomp-bm25-chunks-official830.json').write_text(json.dumps(r,indent=2)+'\n')
