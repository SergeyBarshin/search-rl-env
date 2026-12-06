import csv,json,sqlite3
from pathlib import Path
import numpy as np
import faiss
from search_rl_env.search.agent_search import _fuse
from search_rl_env.evaluation.retrieval import read_evidence
p=Path(__file__).resolve().parent
src=Path('runs/handoff/dima-full-h1/inputs/browse/input')
with (src/'queries.tsv').open(newline='') as h: rows=list(csv.reader(h,delimiter='\t'))
files=sorted((p/'vectors').glob('*.npz'))
assert [i for f in files for i in np.load(f)['ids'].tolist()]==list(range(1,831))
queries=np.concatenate([np.load(f)['vectors'] for f in files])
assert queries.shape==(830,2048) and np.allclose(np.linalg.norm(queries,axis=1),1,atol=1e-5)
faiss.omp_set_num_threads(4)
dense=faiss.read_index('indexes/agent-search/browsecomp-plus-nemotron-g4-nvfp4/index.faiss',faiss.IO_FLAG_MMAP)
scores,neighbors=dense.search(queries,100)
corpus=sqlite3.connect('file:indexes/agent-search/browsecomp-plus.sqlite?mode=ro&immutable=1',uri=True)
db=sqlite3.connect(p/'pool.sqlite')
db.execute("CREATE TABLE IF NOT EXISTS pool(i INTEGER PRIMARY KEY,ranks TEXT NOT NULL)")
lex=sqlite3.connect(p/'lexical.sqlite')
assert lex.execute('SELECT count(*) FROM lex').fetchone()[0]==len(rows)
for i,(sim,nn) in enumerate(zip(scores,neighbors,strict=True)):
    order=[int(n) for _,n in sorted(zip(sim,nn),key=lambda pair:(-pair[0],pair[1]))]
    match=dict(corpus.execute('SELECT rowid,chunk_id FROM chunks WHERE rowid IN ('+','.join('?'*len(order))+')',order)); ids=[match[k] for k in order]
    bm=json.loads(lex.execute('SELECT ids FROM lex WHERE i=?',(i,)).fetchone()[0])
    rrf=_fuse([[(k,) for k in bm],[(k,) for k in ids]],100)
    db.execute('INSERT OR REPLACE INTO pool VALUES (?,?)',(i,json.dumps(dict(bm25=bm,nemotron=ids,rrf=[k for k, in rrf]))))
db.commit()
