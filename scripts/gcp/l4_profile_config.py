"""Print a Google Cloud Batch job specification without submitting a job."""

import argparse
import json
from pathlib import Path
import re


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("bucket", "input-sha256", "service-account", "run-id"):
        parser.add_argument("--" + name, required=True)
    args = parser.parse_args()
    if not re.fullmatch("[0-9a-f]{64}", args.input_sha256):
        parser.error("Expected a lowercase SHA-256 digest")
    worker = Path(__file__).with_name("profile_l4.py").read_text()
    command = ("set -eu\npython -m pip install -q 'google-cloud-storage>=2,<4' "
               "'transformers>=5.2,<6' 'sentence-transformers>=5.4.1,<6'\n"
               "python - <<'PYWORKER'\n" + worker + "\nPYWORKER")
    container = {"imageUri": "docker.io/pytorch/pytorch:2.9.1-cuda12.8-cudnn9-runtime",
                 "entrypoint": "/bin/bash", "commands": ["-c", command]}
    variables = {"BUCKET": args.bucket, "INPUT_SHA256": args.input_sha256, "RUN_ID": args.run_id}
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
