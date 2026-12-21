"""Публикация и проверка завершённого агентного эпизода в приватном GCS."""

import hashlib
import json
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory


def archive_episode(result, events_path, bucket, search_manifest=None):
    if not re.fullmatch(r"[a-z0-9][a-z0-9.-]+[a-z0-9]", bucket):
        raise ValueError("Нужно имя бакета GCS.")
    identifier = result.episode_id
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", identifier):
        raise ValueError("Некорректный episode_id.")
    prefix = f"gs://{bucket}/runs/{identifier}"
    episode = result.model_dump(mode="json", include={
        "episode_id", "task_id", "task", "config", "model_metadata", "trajectory", "usage", "answer",
        "stop_reason", "error", "started_at", "duration_seconds", "prompt_revision", "selected_document_ids",
    })
    events = []
    with Path(events_path).open(encoding="utf-8") as stream:
        for line in stream:
            event = json.loads(line)
            if event.get("episode_id") == identifier:
                events.append({**event, "sequence": len(events) + 1})
    if not events or events[0].get("kind") != "episode_started" or events[-1].get("kind") != "episode_finished":
        raise ValueError("Нужен полный журнал событий эпизода.")
    manifest = {"schema_version": 1, "episode_id": identifier, "task_id": result.task_id,
                "events": len(events), "search": search_manifest, "files": {}}
    paths = {f"episodes/{identifier}.json": json.dumps(episode, ensure_ascii=False),
             f"events/{identifier}/1.jsonl": "".join(json.dumps(e, ensure_ascii=False) + "\n" for e in events)}
    with TemporaryDirectory() as tmp:
        for name in [*paths, "manifest.json"]:
            data = (paths[name] if name in paths else json.dumps(manifest, sort_keys=True)).encode()
            local = Path(tmp) / "upload"
            local.write_bytes(data)
            uri = f"{prefix}/{name}"
            upload = subprocess.run(["gcloud", "storage", "cp", "--if-generation-match=0", str(local), uri],
                                    capture_output=True)
            # Повтор допустим, только если уже записан тот же объект.
            restored = subprocess.run(["gcloud", "storage", "cat", uri], capture_output=True)
            if restored.returncode or restored.stdout != data:
                raise RuntimeError(f"Не удалось подтвердить объект {uri} (cp={upload.returncode}, cat={restored.returncode}).")
            if name in paths:
                manifest["files"][name] = hashlib.sha256(data).hexdigest()
    return f"{prefix}/manifest.json"


class EpisodeCheckpointLog:
    """Синхронно фиксирует границы модельных и инструментальных вызовов до следующего хода."""

    def __init__(self, bucket, task, project=None):
        from google.cloud import storage

        self.bucket = storage.Client(project=project).bucket(bucket)
        self.task = task
        self.sequence = 0

    def write(self, event):
        from google.api_core.exceptions import PreconditionFailed
        from search_rl_env.profiling import safe_event_record

        if event.kind not in {"episode_started", "model_started", "model_finished", "tool_started",
                              "tool_finished", "episode_finished"}:
            return
        data = event.model_dump(mode="json")
        record = safe_event_record("progress", data)
        if event.kind == "episode_started":
            record["task"] = self.task.model_dump(mode="json")
        if event.kind == "model_finished":
            message = data["details"].get("message") or {}
            record["message"] = {key: message[key] for key in ("role", "content", "tool_calls") if key in message}
        if event.kind.startswith("tool_"):
            record["action"] = {key: data["details"][key] for key in ("arguments", "result") if key in data["details"]}
        sequence = self.sequence + 1
        record["sequence"] = sequence
        payload = json.dumps(record, ensure_ascii=False).encode()
        key = f"runs/{event.episode_id}/checkpoints/{sequence:06}.json"
        blob = self.bucket.blob(key)
        try:
            blob.upload_from_string(payload, content_type="application/json", if_generation_match=0)
        except PreconditionFailed:
            if blob.download_as_bytes() != payload:
                raise ValueError(f"Конфликт событий в {key}")
        self.sequence = sequence
