import json
import subprocess
from pathlib import Path
import mlflow
p=Path(__file__).resolve().parent
client=mlflow.MlflowClient(tracking_uri="sqlite:///"+str(p.parent/"l4-profile/mlflow.db"))
exp=client.get_experiment_by_name("agent-search-replay") or client.get_experiment(client.create_experiment("agent-search-replay",artifact_location=(p/"mlflow-artifacts").as_uri()))
ridpath=p/"mlflow-run-id"
if not ridpath.exists():
    job=json.loads((p/"submitted.json").read_text())
    rid=client.create_run(exp.experiment_id,tags={"batch.job_uid":job["uid"],"billing.status":"pending_reconciliation"},run_name="browsecomp-nemotron-nvfp4-replay1000").info.run_id
    ridpath.write_text(rid)
    config=json.loads(Path("data/agent-search/browsecomp-glm-1000-v1/manifest.json").read_text())
    for k,v in dict(seed=config["seed"],dataset_sha256=config["rows_sha256"],budget_usd_project=20,query_prefix="query: ",passage_prefix="passage: ",batch_size=8,model_revision="f630128278eb245579d3ea022b4f659fbd614318",git_head=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()).items():
        client.log_param(rid,k,v)
    for name in ("job.json","submitted.json","score.py"):
        client.log_artifact(rid,str(p/name))
else:
    rid=ridpath.read_text()
if (p/"quality.json").exists():
    quality=json.loads((p/"quality.json").read_text())
    for k,v in quality["means"].items():
        client.log_metric(rid,k,v)
    for name in ("quality.json","job-result.json"):
        client.log_artifact(rid,str(p/name))
    seconds=float(json.loads((p/"job-result.json").read_text())["status"]["runDuration"].rstrip("s"))
    client.log_metric(rid,"batch_run_seconds",seconds)
    client.log_metric(rid,"estimated_compute_usd",seconds*0.25875/3600)
    client.set_terminated(rid)
print(rid)
