"""Отправка калибровки Nemotron на одну Spot L4 через Google Cloud Batch."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import random
import subprocess
from tempfile import TemporaryDirectory

from google.cloud import storage
from google.api_core.exceptions import PreconditionFailed
from search_rl_env.search.agent_search import LocalAgentSearch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("project", "bucket", "service-account", "job-id", "snapshot"):
        parser.add_argument("--" + name, required=True)
    args = parser.parse_args()
    store = LocalAgentSearch(args.snapshot)
    ids = sorted(random.Random(42).sample(range(1, store.manifest["chunks"] + 1), 4096))
    rows = []
    for identifier in ids:
        rowid, title, text = store.embedding_rows(identifier - 1, 1)[0]
        rows.append({"id": rowid, "text": f"{title}\n{text}" if title else text})
    data = gzip.compress(json.dumps(rows, ensure_ascii=False).encode(), mtime=0)
    digest = hashlib.sha256(data).hexdigest()
    blob = storage.Client(project=args.project).bucket(args.bucket).blob(f"inputs/{digest}.json.gz")
    try:
        blob.upload_from_string(data, if_generation_match=0)
    except PreconditionFailed:
        if hashlib.sha256(blob.download_as_bytes()).hexdigest() != digest:
            raise ValueError("Хеш существующего объекта не совпадает.")
    worker = Path(__file__).with_name("encode_shards.py").read_text()
    command = ("set -eu\npython -c 'import torch; print(torch.cuda.get_device_name(0), flush=True)'\n"
               "python - <<'PYWORKER'\n" + worker + "\nPYWORKER")
    image = ("us-central1-docker.pkg.dev/os-jev-ru/search-profiles/nemotron"
             "@sha256:aabd28494ee17f8c063b9d5c30b522681d13a6c1ce615869a4e2ed5d36bb34ac")
    task = {"runnables": [{"container": {"imageUri": image,
             "entrypoint": "/bin/bash", "commands": ["-c", command]}}],
            "environment": {"variables": {"CHECKPOINT_BUCKET": args.bucket, "INPUT_SHA256": digest}},
            "computeResource": {"cpuMilli": 4000, "memoryMib": 12000},
            "maxRunDuration": "2400s", "maxRetryCount": 2,
            "lifecyclePolicies": [{"action": "RETRY_TASK", "actionCondition": {"exitCodes": [50001]}}]}
    config = {"taskGroups": [{"taskCount": 1, "parallelism": 1, "taskSpec": task}],
              "allocationPolicy": {"instances": [{"installGpuDrivers": True, "policy": {
                  "machineType": "g2-standard-4", "provisioningModel": "SPOT",
                  "bootDisk": {"sizeGb": 100, "type": "pd-balanced"}}}],
                  "serviceAccount": {"email": args.service_account}},
              "logsPolicy": {"destination": "CLOUD_LOGGING"}}
    with TemporaryDirectory() as folder:
        path = Path(folder) / "job.json"
        path.write_text(json.dumps(config))
        subprocess.run(["gcloud", "batch", "jobs", "submit", args.job_id, "--location=us-central1",
                        "--project=" + args.project, "--config=" + str(path)], check=True)
    print("input_sha256", digest)


if __name__ == "__main__":
    main()
