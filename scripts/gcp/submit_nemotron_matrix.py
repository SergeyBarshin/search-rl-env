"""Индексация открытых корпусов по закреплённому профилю G4. По умолчанию только план."""
import argparse
import hashlib
import json
from pathlib import Path
import time

from google.auth.transport.requests import AuthorizedSession
from google.cloud import storage

ROOT = Path("runs/nemotron-dec21")
TEMPLATE = Path("runs/agent-search/browsecomp-full-g4-nvfp4/vgpu-r3/job.json")
TEMPLATE_HASH = "39c3c4c8b7b41b5d286b48a97d891fd7088e5bb0810f97fca1e3cc63e0f707cb"
PROJECT = "os-jev-ru"
BUCKET = "os-jev-ru-search-checkpoints"
URL = f"https://batch.googleapis.com/v1/projects/{PROJECT}/locations/us-central1/jobs"
PROFILES = {"trust": (4, 3), "remaining": (1, 36)}


def plan(name, manifest, now):
    tasks, hours = PROFILES[name]
    raw = TEMPLATE.read_bytes()
    if hashlib.sha256(raw).hexdigest() != TEMPLATE_HASH:
        raise ValueError("Шаблон G4 изменился")
    job = json.loads(raw)
    group = job["taskGroups"][0]
    group.update(taskCount=tasks, parallelism=tasks, taskCountPerNode=1)
    spec = group["taskSpec"]
    spec.pop("lifecyclePolicies", None)
    spec.update(maxRetryCount=0, maxRunDuration=f"{hours * 3600}s")
    spec["environment"]["variables"] = dict(CHECKPOINT_BUCKET=BUCKET, INPUT_MANIFEST_SHA256=manifest,
        STOP_AT_EPOCH=str(int(now + (hours + (5 if name == "remaining" else 0)) * 3600)))
    script = spec["runnables"][0]["script"]
    text = script["text"]
    source = 'for page in manifest["pages"]:'
    if text.count(source) != 1 or text.count("-e STOP_AT_EPOCH") != 1:
        raise ValueError("Несовместимый воркер")
    text = text.replace("-e STOP_AT_EPOCH", "-e STOP_AT_EPOCH -e BATCH_TASK_INDEX -e BATCH_TASK_COUNT")
    script["text"] = text.replace(source, 'for page in manifest["pages"][int(os.environ["BATCH_TASK_INDEX"])::int(os.environ["BATCH_TASK_COUNT"])]:')
    job["labels"] = {"experiment": "search-dec21", "corpus": name}
    return job


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", choices=PROFILES)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    name = args.corpus
    pages = []
    sources = {}
    for corpus in (["hotpot", "trust"] if name == "remaining" else [name]):
        raw = (ROOT / f"{corpus}.json").read_bytes()
        sources[corpus] = hashlib.sha256(raw).hexdigest()
        info = json.loads(raw)
        count = 0
        for page in info["pages"]:
            if page["start"] != count or page["count"] < 1:
                raise ValueError("Некорректное покрытие")
            count += page["count"]
        if count != info["corpus"]["chunks"]:
            raise ValueError("Неполный корпус")
        pages.extend(info["pages"])
    if name == "remaining":
        if not (ROOT / "trust-submitted.json").is_file():
            raise ValueError("Нужен исходный запуск TRuST")
        # Порядок важен. Пока первая задача занята TRuST, второй воркер начинает с Hotpot.
        data = json.dumps(dict(sources=sources, pages=pages), separators=(",", ":")).encode()
        (ROOT / "remaining.json").write_bytes(data)
    else:
        data = raw
    digest = hashlib.sha256(data).hexdigest()
    count = sum(page["count"] for page in pages)
    identifier = f"search-dec21-{name}-{digest[:12]}"
    dest = ROOT / f"{name}-job.json"
    job = plan(name, digest, time.time())
    print(identifier, count, PROFILES[name], flush=True)
    if not args.execute:
        return
    client = storage.Client(project=PROJECT)
    blob = client.bucket(BUCKET).blob(f"inputs/{digest}.manifest.json")
    if name == "remaining" and not blob.exists():
        blob.upload_from_string(data, if_generation_match=0)
    if blob.download_as_bytes() != data:
        raise ValueError("Удалённый манифест изменился")
    with dest.open("x") as stream:
        json.dump(job, stream)
    session = AuthorizedSession(client._credentials)
    response = session.post(URL, params={"jobId": identifier}, json=job, timeout=60)
    if not response.ok:
        print(response.json()["error"]["message"][:350])
        response.raise_for_status()
    (ROOT / f"{name}-submitted.json").write_text(response.text)
    print(response.json()["name"])


if __name__ == "__main__":
    main()
