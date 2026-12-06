"""Два независимых прогона по опубликованному документному FAISS Qwen."""
import asyncio,csv,hashlib,json,sys,uuid
from pathlib import Path
import numpy as np
import faiss
sys.path.insert(0,str(Path('examples').resolve()))
from serve_browsecomp_dense import open_http, MODEL, QUERY_PREFIX
from search_rl_env.evaluation.retrieval import read_evidence
p=Path(__file__).resolve().parent
official=Path('runs/handoff/dima-full-h1/inputs/browse/input')
glm=Path('data/agent-search/browsecomp-glm-1000-v1')
source=Path('data/text-retrieval/browsecomp-plus/qwen-faiss')
index=faiss.read_index(str(source/'index.faiss'))
docids=json.loads((source/'docids.json').read_bytes())
index_meta=json.loads((source/'manifest.json').read_bytes())
assert index.ntotal==len(docids)==100195
qrels=read_evidence(official/'qrel_evidence.txt')
assert hashlib.sha256((official/'qrel_evidence.txt').read_bytes()).hexdigest()==json.loads((official/'source.json').read_bytes())['qrels_sha256']
budget=.10
spent=0.
async def measure(panel,rows,input_hash):
 global spent
 out=p/panel;out.mkdir(exist_ok=True)
 async with open_http() as http:
    for start in range(0,len(rows),32):
        f=out/f'{start:04}.npz'
        if f.exists():
            with np.load(f) as z: spent+=float(z['cost'])
            continue
        batch=rows[start:start+32]
        texts=[QUERY_PREFIX+q for i,q in batch]
        reserve=sum(len(text.encode())+16 for text in texts)*.05/1e6
        if spent+reserve>budget: raise ValueError('query budget')
        for attempt in range(4):
            response=await http.post('embeddings',json={'model':MODEL,'input':texts,'encoding_format':'float','provider':{'max_price':{'prompt':.05}},'session_id':'browsecomp-qwen-two-panels'})
            if response.status_code in (429,502,503,504) and attempt<3:
                await asyncio.sleep(4*(attempt+1));continue
            if response.status_code!=200:raise RuntimeError('Embedding endpoint HTTP '+str(response.status_code))
            break
        data=response.json()
        assert data['model'].lower()==MODEL.lower()
        items=sorted(data['data'],key=lambda x:x['index']);assert [x['index'] for x in items]==list(range(len(batch)))
        vs=np.array([x['embedding'] for x in items],dtype='float32')
        assert vs.shape==(len(batch),4096) and np.all(np.isfinite(vs)) and np.all(np.linalg.norm(vs,axis=1)>0)
        usage=data['usage']; cost=usage.get('cost'); cost=float(cost if cost is not None else usage['total_tokens']*.05/1e6)
        np.savez(f,vectors=vs,cost=cost,tokens=int(usage['total_tokens']))
        spent+=cost
 vecs=np.concatenate([np.load(f)['vectors'] for f in sorted(out.glob('*.npz')) if f.stem.isdigit()])
 assert len(rows)==len(vecs)
 faiss.omp_set_num_threads(4)
 _,neighbors=index.search(vecs,1000);np.save(out/'doc_positions.npy',neighbors)
 metrics={}
 for k in (5,10,100,1000):
    sets=[{docids[i] for i in ranked[:k]} & qrels[qid] for (qid,_),ranked in zip(rows,neighbors,strict=True)]
    metrics['recall_'+str(k)]=np.mean([len(s)/len(qrels[qid]) for (qid,_),s in zip(rows,sets)])
    metrics['hit_'+str(k)]=np.mean([bool(s) for s in sets])
 vals=[]
 for (qid,_),ranking in zip(rows,neighbors):
    weights=1/np.log2(np.arange(2,12)); gains=[docids[i] in qrels[qid] for i in ranking[:10]]
    vals.append(np.dot(gains,weights)/weights[:min(10,len(qrels[qid]))].sum())
 metrics['ndcg_10']=np.mean(vals)
 report=dict(panel=panel,queries=len(rows),tasks=len({q for q,_ in rows}),query_sha256=input_hash,index_revision=index_meta['search_revision'],model=MODEL,query_prefix=QUERY_PREFIX,unit='document',qrels='evidence',metrics=metrics,embedding_cost_usd=sum(float(np.load(f)['cost']) for f in out.glob('*.npz')))
 (out/'quality.json').write_text(json.dumps(report,indent=2)+'\n');print(report,flush=True)
async def main():
 f=official/'queries.tsv';d=hashlib.sha256(f.read_bytes()).hexdigest()
 assert d==json.loads((official/'source.json').read_bytes())['questions_sha256']
 with f.open(newline='') as h: rows=list(csv.reader(h,delimiter='\t'))
 assert len(rows)==len(set(r[0] for r in rows))==830
 await measure('official830',rows,d)
 f=glm/'search_calls.jsonl';d=hashlib.sha256(f.read_bytes()).hexdigest();assert d==json.loads((glm/'manifest.json').read_bytes())['rows_sha256']
 calls=[json.loads(line) for line in f.read_bytes().splitlines()]; assert len(calls)==1000 and all(len(c['queries'])==1 for c in calls)
 await measure('glm1000',[(c['task_id'],c['queries'][0]) for c in calls],d)
asyncio.run(main())
