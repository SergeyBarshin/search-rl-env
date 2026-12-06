import json
from pathlib import Path
import mlflow
p=Path(__file__).resolve().parent
client=mlflow.MlflowClient(tracking_uri='sqlite:///'+str(p.parent/'l4-profile/mlflow.db'))
for panel in ('official830','glm1000'):
    f=Path('docs/results')/('browsecomp-qwen8b-'+panel+'.json')
    summary=json.loads(f.read_bytes())
    rid=client.create_run(client.get_experiment_by_name('agent-search-replay').experiment_id,run_name='qwen8b-document-'+panel).info.run_id
    for k in ['model','query_prefix','index_revision','query_sha256','evidence_qrels_sha256','gold_qrels_sha256','panel']:client.log_param(rid,k,summary[k])
    client.log_param(rid,'both_panels_embedding_budget_usd',0.10)
    for k,v in summary['evidence_metrics'].items():client.log_metric(rid,'evidence_'+k,v)
    for k,v in summary['gold_metrics'].items():client.log_metric(rid,'gold_'+k,v)
    client.log_metric(rid,'embedding_cost_usd',summary['embedding_cost_usd'])
    summary['mlflow_run_id']=rid;f.write_text(json.dumps(summary,indent=2)+'\n')
    for artifact in [f,p/'aggregate.py',p/'measure.py']:client.log_artifact(rid,str(artifact))
    client.set_terminated(rid)
