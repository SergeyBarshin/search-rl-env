import hashlib,json,time
from pathlib import Path
import mlflow
p=Path(__file__).resolve().parent
c=mlflow.MlflowClient(tracking_uri='sqlite:///'+str(p.parent/'l4-profile/mlflow.db'))
rid=c.create_run(c.get_experiment_by_name('agent-search-replay').experiment_id,run_name='browsecomp-jina35-two-panels',tags={'stage':'waiting_on_qwen'}).info.run_id
(p/'mlflow-run-id').write_text(rid)
for k,v in dict(model='jinaai/jina-reranker-v3.5',revision='e8a93f33f0b22108f8c2364f8484ce3422552fbc',context_limit=16384,input_order='RRF',depth=100,top_k=5,max_result_chars=5000,panels='glm1000,official830',budget_project_usd=20,worker_sha256=hashlib.sha256((p/'worker.py').read_bytes()).hexdigest()).items():
    c.log_param(rid,k,v)
for f in ('worker.py','submit_after_qwen.py'):c.log_artifact(rid,str(p/f))
while True:
    state=json.loads((p/'status.json').read_text())
    if state['state'] in ('SUCCEEDED','FAILED','BUDGET_LIMIT'):break
    time.sleep(50)
for panel in state.get('completed',[]):
    f=Path('docs/results')/f'browsecomp-jina35-{panel}.json'
    data=json.loads(f.read_text());data['mlflow_run_id']=rid;f.write_text(json.dumps(data,indent=2)+'\n')
    for k,v in data['metrics']['jinaai/jina-reranker-v3.5'].items():c.log_metric(rid,panel+'.'+k,v)
    c.log_artifact(rid,str(f))
for f in ('status.json','job.json','job-result.json'):
    if (p/f).exists():c.log_artifact(rid,str(p/f))
if (p/'job-result.json').exists():
    sec=float(json.loads((p/'job-result.json').read_text())['status']['runDuration'].rstrip('s'))
    c.log_metric(rid,'estimated_compute_usd',sec*.402748/3600)
c.set_tag(rid,'stage',state['state']);c.set_terminated(rid,status='FINISHED' if state['state']=='SUCCEEDED' else 'FAILED')
