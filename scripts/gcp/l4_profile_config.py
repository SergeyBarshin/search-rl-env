"""Print a Google Cloud Batch job specification without submitting a job."""

import argparse
import hashlib
import json
from pathlib import Path
import re


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("bucket", "input-sha256", "service-account", "run-id", "image", "budget-usd"):
        parser.add_argument("--" + name, required=True)
    args = parser.parse_args()
    if not re.fullmatch("[0-9a-f]{64}", args.input_sha256):
        parser.error("Expected a lowercase SHA-256 digest")
    worker = Path(__file__).with_name("profile_l4.py").read_text()
    if not re.fullmatch(r"[^\s@]+@sha256:[0-9a-f]{64}", args.image):
        parser.error("Provide an immutable image URI with its sha256 digest")
    if not re.fullmatch(r"(?:0|[1-9][0-9]*)(?:\.[0-9]+)?", args.budget_usd) or float(args.budget_usd) <= 0:
        parser.error("Expected a positive USD budget")
    command = "set -eu\npython - <<'PYWORKER'\n" + worker + "\nPYWORKER"
    container = {"imageUri": args.image, "entrypoint": "/bin/bash", "commands": ["-c", command]}
    variables = {"BUCKET": args.bucket, "INPUT_SHA256": args.input_sha256, "RUN_ID": args.run_id,
                 "IMAGE_URI": args.image, "BUDGET_USD": args.budget_usd,
                 "WORKER_SHA256": hashlib.sha256(worker.encode()).hexdigest()}
    task = {"runnables": [{"container": container}], "environment": {"variables": variables},
            "computeResource": {"cpuMilli": 4000, "memoryMib": 12000},
            "maxRunDuration": "2400s", "maxRetryCount": 1,
            "lifecyclePolicies": [{"action": "RETRY_TASK", "actionCondition": {"exitCodes": [50001]}}]}
    policy = {"machineType": "g2-standard-4", "provisioningModel": "SPOT",
              "bootDisk": {"sizeGb": 100, "type": "pd-balanced"}}
    job = {"taskGroups": [{"taskCount": 1, "taskSpec": task}],
           "allocationPolicy": {"instances": [{"installGpuDrivers": True, "policy": policy}],
                                "serviceAccount": {"email": args.service_account}},
           "logsPolicy": {"destination": "CLOUD_LOGGING"}}
    print(json.dumps(job, indent=2))


if __name__ == "__main__":
    main()
