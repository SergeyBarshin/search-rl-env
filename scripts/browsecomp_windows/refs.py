import base64
import hashlib
import json
import sys
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem

sys.path.insert(0, str(Path("examples").resolve()))
from prepare_browsecomp_plus import PUBLIC_CANARY, QUESTIONS_REVISION

p = Path("runs/agent-search/browsecomp-postprocess")
sample = json.loads((p / "pilot-tasks.json").read_text())
ref = {}
hub = HfFileSystem(token=False)
for shard in range(6):
    name = f"datasets/Tevatron/browsecomp-plus@{QUESTIONS_REVISION}/data/test-{shard:05d}-of-00006.parquet"
    with hub.open(name, "rb", block_size=32768) as s:
        for batch in pq.ParquetFile(s).iter_batches(columns=["query_id", "answer"]):
            for r in batch.to_pylist():
                i = str(r["query_id"])
                if i not in sample:
                    continue
                key = hashlib.sha256(PUBLIC_CANARY).digest()
                raw = base64.b64decode(r["answer"], validate=True)
                ref[i] = bytes(
                    v ^ key[n % len(key)] for n, v in enumerate(raw)
                ).decode()
assert set(ref) == set(sample)
(p / "references.private.json").write_text(json.dumps(ref))
print("reference count", len(ref))
