"""Log Batch history and exported, job-labelled resource charges to an existing MLflow run."""

import argparse
import json
import re
import subprocess


def cloud_json(*args):
    return json.loads(subprocess.check_output(args, text=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("project", "job-id", "billing-table", "mlflow-run-id"):
        parser.add_argument("--" + name, required=True)
    args = parser.parse_args()
    if not re.fullmatch(r"[a-z0-9-]+\.\w+\.\w+", args.billing_table):
        parser.error("Expected project.dataset.table")
    flags = ["--project=" + args.project, "--location=us-central1", "--format=json"]
    job = cloud_json("gcloud", "batch", "jobs", "describe", args.job_id, *flags)
    if job["status"]["state"] not in {"SUCCEEDED", "FAILED"}:
        parser.error("Reconcile a terminal Batch job")
    task = cloud_json("gcloud", "batch", "tasks", "describe", "0", "--task_group=group0",
                      "--job=" + args.job_id, *flags)
    env = job["taskGroups"][0]["taskSpec"]["environment"]["variables"]
    sql = f"""
        SELECT sku.id AS sku_id, sku.description AS sku, usage.unit AS unit, currency,
               SUM(usage.amount) AS quantity,
               SUM(cost + IFNULL((SELECT SUM(c.amount) FROM UNNEST(credits) c), 0)) AS net_cost
        FROM `{args.billing_table}`
        WHERE project.id = @project AND EXISTS (
            SELECT 1 FROM UNNEST(labels) l WHERE l.key = 'batch-job-uid' AND l.value = @uid)
        GROUP BY sku_id, sku, unit, currency
    """
    rows = cloud_json("bq", "--project_id=" + args.project, "--format=json", "query",
                      "--use_legacy_sql=false", "--maximum_bytes_billed=1000000000",
                      "--parameter=project:STRING:" + args.project,
                      "--parameter=uid:STRING:" + job["uid"], sql)
    from mlflow import MlflowClient

    client = MlflowClient()
    run = args.mlflow_run_id
    previous = client.get_run(run).data.tags.get("batch.job_uid")
    if previous and previous != job["uid"]:
        parser.error("MLflow run already belongs to a different Batch job")
    client.set_tag(run, "batch.job_uid", job["uid"])
    client.log_dict(run, {"job": job["name"], "uid": job["uid"], "status": job["status"],
                          "attempt_history": task["status"], "budget_usd": env["BUDGET_USD"],
                          "image": env["IMAGE_URI"], "input_sha256": env["INPUT_SHA256"],
                          "attempt_manifests": f"gs://{env['BUCKET']}/profiles/{env['RUN_ID']}/{env['INPUT_SHA256']}/attempts/",
                          "exported_usage": rows}, "batch/manifest.json")
    client.set_tag(run, "billing.status", "exported_to_date" if rows else "pending_export")
    for currency in sorted({row["currency"] for row in rows}):
        total = sum(float(row["net_cost"]) for row in rows if row["currency"] == currency)
        client.log_metric(run, "batch.net_cost." + currency, total)


if __name__ == "__main__":
    main()
