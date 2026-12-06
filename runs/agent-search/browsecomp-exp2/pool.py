import concurrent.futures
import json
import hashlib
import threading
import sqlite3
from pathlib import Path
import numpy as np
from search_rl_env.search.agent_search import LocalAgentSearch, _fuse
run=Path(__file__).resolve().parent
cache=sqlite3.connect(run/'pool.sqlite')
cache.execute("CREATE TABLE IF NOT EXISTS pool(i INTEGER PRIMARY KEY, ranks TEXT NOT NULL)")
src=Path('data/agent-search/browsecomp-glm-1000-v1')
raw=(src/'search_calls.jsonl').read_bytes()
assert hashlib.sha256(raw).hexdigest()==json.loads((src/'manifest.json').read_bytes())['rows_sha256']
rows=[json.loads(line) for line in raw.splitlines()]
base=run.parent/'nemotron-replay1000'
assert json.loads((base/'quality.json').read_bytes())['dataset_sha256']==hashlib.sha256(raw).hexdigest()
dense=np.load(base/'rankings.npz')
nn,ss=dense['chunk_rowids'],dense['scores']
local=LocalAgentSearch('indexes/agent-search/browsecomp-plus.sqlite')
def collect(i):
    row=rows[i]
    lexical=local._candidates(row['queries'][0],None)
    order=[int(v) for _,v in sorted(zip(ss[i],nn[i]),key=lambda x:(-x[0],x[1]))]
    with local._connect() as db:
        doc=dict(db.execute("SELECT rowid,chunk_id FROM chunks WHERE rowid IN ("+','.join('?'*len(order))+")",order))
    dense_hits=[(doc[v],) for v in order]
    bm=[(r[0],) for r in lexical]
    return i,json.dumps(dict(bm25=[x[0] for x in bm],rrf=[x[0] for x in _fuse([bm,dense_hits],100)]))
done={x[0] for x in cache.execute('SELECT i FROM pool')}
with concurrent.futures.ThreadPoolExecutor(max_workers=5) as executor:
    work=[executor.submit(collect,i) for i in range(len(rows)) if i not in done]
    for f in concurrent.futures.as_completed(work):
        cache.execute('INSERT INTO pool VALUES (?,?)',f.result());cache.commit()
        done.add(f.result()[0])
        if len(done)%25==0:print(len(done),flush=True)
