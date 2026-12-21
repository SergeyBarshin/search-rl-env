"""Сводка Google Batch и завершённых страниц по каждому корпусу."""
import json
from pathlib import Path
from google.cloud import storage
from google.auth.transport.requests import AuthorizedSession
from submit_nemotron_matrix import PROJECT, URL, ROOT, BUCKET


def main():
    client = storage.Client(project=PROJECT)
    session = AuthorizedSession(client._credentials)
    revision = "f630128278eb245579d3ea022b4f659fbd614318"
    profile = "nvfp4-vllm025-b8-s128-v1"
    prefixes = set()
    for path in ROOT.glob("*-submitted.json"):
        job = json.loads(path.read_text())
        name = job["name"].split("/")[-1]
        response = session.get(f"{URL}/{name}", timeout=20)
        response.raise_for_status()
        status = response.json()["status"]
        corpus = job["labels"]["corpus"]
        if not prefixes:
            prefixes = {b.name for b in client.list_blobs(BUCKET, prefix=f"vectors/{revision}/",
                        match_glob=f"vectors/{revision}/*/{profile}/complete.json")}
        pages = json.loads((ROOT / f"{corpus}.json").read_text())["pages"]
        done = [p for p in pages if f"vectors/{revision}/{p['sha256']}/{profile}/complete.json" in prefixes]
        report = dict(corpus=corpus, state=status["state"], groups=status.get("taskGroups"),
                      pages=len(done), total=len(pages), chunks=sum(p["count"] for p in done),
                      duration=status.get("runDuration"))
        print(report, flush=True)
        (ROOT / f"{corpus}-status.json").write_text(json.dumps(dict(report=report, status=status), indent=2))


if __name__ == "__main__":
    main()
