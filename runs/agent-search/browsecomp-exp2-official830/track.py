import hashlib,json,subprocess,time
from pathlib import Path
import mlflow
p=Path(__file__).resolve().parent
c=mlflow.MlflowClient(tracking_uri="sqlite:///"+str(p.parent/"l4-profile/mlflow.db"))
run=json.loads((p/'run.json').read_text())
params={'seed':42,'corpus':'browsecomp-plus-en','top_k':5,'pool_depth':100,'rrf_k':60,'max_chars':5000,'max_snippet_chars':2000,'rerank_dtype':'bfloat16','project_budget_usd':20,'dataset_sha256':run['dataset_sha256'],'git_head':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()}
params.update({m:s for m,s in run['models'].items()})
rid=c.create_run(c.get_experiment_by_name('agent-search-replay').experiment_id,tags={'batch.job_uid':json.loads((p/'submitted.json').read_text())['uid'],'billing.status':'pending_reconciliation'},run_name='browsecomp-official830-rrf-rerank').info.run_id
(p/'mlflow-run-id').write_text(rid)
for k,v in params.items():c.log_param(rid,k,v)
for f in ('worker.py','pool.py','score.py','run.json','rerank-job.json','submitted.json'):c.log_artifact(rid,str(p/f))
last=None
while True:
 if (p/'quality.json').exists():
    blob=(p/'quality.json').read_bytes()
    if blob!=last:
        q=json.loads(blob)
        for group,metrics in q['metrics'].items():
            for k,v in metrics.items(): c.log_metric(rid,group.split('/')[-1]+'.'+k,v)
        c.log_artifact(rid,str(p/'quality.json'))
        last=blob
 if (p/'job-result.json').exists():
    state=json.loads((p/'job-result.json').read_text())['status']
    c.log_artifact(rid,str(p/'job-result.json'))
    seconds=float(state['runDuration'].rstrip('s'))
    c.log_metric(rid,'batch_run_seconds',seconds)
    c.log_metric(rid,'estimated_compute_usd',seconds*.402748/3600)
    c.set_terminated(rid,status='FINISHED' if state['state']=='SUCCEEDED' else 'FAILED')
    break
 time.sleep(45)
