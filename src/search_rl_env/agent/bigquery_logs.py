"""Индекс завершённых эпизодов в BigQuery поверх проверенных архивов GCS."""

import argparse
import hashlib
import json
import re

from google.cloud import bigquery, storage


class AgentLogIndex:
    def __init__(self, project, dataset, location):
        if not re.fullmatch(r"[a-z0-9-]+", project) or not re.fullmatch(r"[A-Za-z0-9_]+", dataset):
            raise ValueError("Неверное имя проекта или датасета.")
        self.client = bigquery.Client(project=project, location=location, client_options={
            "api_endpoint": f"https://bigquery.{location}.rep.googleapis.com"})
        self.storage = storage.Client(project=project)
        self.dataset = f"{project}.{dataset}"
        definition = bigquery.Dataset(self.dataset)
        definition.location = location
        self.client.create_dataset(definition, exists_ok=True)
        self.query(f"""CREATE TABLE IF NOT EXISTS `{self.dataset}.episodes` (
            run_id STRING, episode_id STRING, task_id STRING, started_at TIMESTAMP,
            model STRING, prompt_revision STRING, corpus_id STRING, corpus_revision STRING,
            index_revision STRING, stop_reason STRING, prompt_tokens INT64, completion_tokens INT64,
            cost_usd FLOAT64, archive_uri STRING, calls JSON)
            PARTITION BY DATE(started_at) CLUSTER BY episode_id, task_id""")
        self.query(f"""CREATE VIEW IF NOT EXISTS `{self.dataset}.tool_calls` AS
            SELECT run_id, episode_id, task_id, started_at, corpus_id, index_revision, archive_uri,
              pos + 1 AS action_position, INT64(call.step) AS step,
              JSON_VALUE(call.id) AS tool_call_id, JSON_VALUE(call.name) AS tool_name,
              JSON_VALUE(call.arguments) AS arguments, LAX_BOOL(call.ok) AS ok,
              JSON_VALUE(call.error_code) AS error_code, FLOAT64(call.duration_seconds) AS duration_seconds,
              ARRAY(SELECT AS STRUCT JSON_VALUE(hit.doc_id) AS doc_id, JSON_VALUE(hit.chunk_id) AS chunk_id,
                INT64(hit.rank) AS rank FROM UNNEST(JSON_QUERY_ARRAY(call.hits)) hit
                WITH OFFSET n ORDER BY n) AS hits
            FROM `{self.dataset}.episodes`, UNNEST(JSON_QUERY_ARRAY(calls)) call WITH OFFSET pos""")

    def query(self, sql, parameters=()):
        config = bigquery.QueryJobConfig(maximum_bytes_billed=100 * 1024**2, query_parameters=list(parameters))
        return list(self.client.query(sql, job_config=config).result())

    def sync(self, bucket, manifest_key):
        archive = self.storage.bucket(bucket)
        manifest = json.loads(archive.blob(manifest_key).download_as_bytes())
        identifier = manifest["episode_id"]
        key = f"episodes/{identifier}.json"
        prefix = manifest_key.rsplit("/", 1)[0]
        body = archive.blob(f"{prefix}/{key}").download_as_bytes()
        if hashlib.sha256(body).hexdigest() != manifest["files"][key]:
            raise ValueError("SHA-256 эпизода не совпадает с манифестом.")
        episode = json.loads(body)
        if episode["episode_id"] != identifier or episode["task_id"] != manifest["task_id"]:
            raise ValueError("Идентификаторы эпизода не совпадают.")
        calls = []
        for step in episode["trajectory"]:
            for action in step["actions"]:
                result = action["result"]
                calls.append(dict(step=step["step"], id=action["tool_call_id"], name=action["name"],
                                  arguments=action["arguments"], ok=result.get("ok"),
                                  error_code=(result.get("error") or {}).get("code"),
                                  duration_seconds=action["duration_seconds"],
                                  hits=[{k: h.get(k) for k in ("doc_id", "chunk_id", "rank")}
                                        for h in result.get("hits", [])]))
        usage = episode["usage"]
        fields = {
            "run_id": ("STRING", prefix.split("/")[-1]), "episode_id": ("STRING", identifier),
            "task_id": ("STRING", episode["task_id"]), "started_at": ("TIMESTAMP", episode["started_at"]),
            "model": ("STRING", episode["model_metadata"].get("model")),
            "prompt_revision": ("STRING", episode.get("prompt_revision")),
            "corpus_id": ("STRING", episode["task"]["corpus_id"]),
            "corpus_revision": ("STRING", episode["task"].get("corpus_revision")),
            "index_revision": ("STRING", (manifest.get("search") or {}).get("index_revision")),
            "stop_reason": ("STRING", episode["stop_reason"]), "prompt_tokens": ("INT64", usage.get("prompt_tokens")),
            "completion_tokens": ("INT64", usage.get("completion_tokens")), "cost_usd": ("FLOAT64", usage.get("cost")),
            "archive_uri": ("STRING", f"gs://{bucket}/{manifest_key}"), "calls": ("STRING", json.dumps(calls)),
        }
        parameters = [bigquery.ScalarQueryParameter(k, t, v) for k, (t, v) in fields.items()]
        values = ", ".join("PARSE_JSON(@calls)" if k == "calls" else f"@{k}" for k in fields)
        self.query(f"""MERGE `{self.dataset}.episodes` t USING (SELECT @episode_id AS id) s
            ON DATE(t.started_at)=DATE(@started_at) AND t.episode_id=s.id
            WHEN NOT MATCHED THEN INSERT ({', '.join(fields)}) VALUES ({values})""", parameters)
        return len(calls)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", required=True)
    parser.add_argument("--bucket", required=True)
    parser.add_argument("--dataset", default="agent_logs")
    parser.add_argument("--location", default="us-central1")
    args = parser.parse_args()
    index = AgentLogIndex(args.project, args.dataset, args.location)
    for blob in index.storage.list_blobs(args.bucket, prefix="runs/", match_glob="runs/*/manifest.json"):
        print(blob.name, index.sync(args.bucket, blob.name))


if __name__ == "__main__":
    main()
