"""Экспорт проверенного SQLite replay в форматы исследовательского пакета."""

import argparse
from contextlib import closing
import json
from pathlib import Path
import sqlite3

from jsonschema import Draft202012Validator

from run_craftbeer_smoke import FIXTURES, REVISION, SOURCE
from search_rl_env.agent.tools import tool_schemas
from search_rl_env.search.local import digest_file, fingerprint

ROOT = Path(__file__).resolve().parents[1]
DESIGN = ROOT / "agent_research_design"


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as artifact:
        artifact.write(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    return digest_file(path)


def export(database, replay, output, schemas):
    if digest_file(database) != REVISION or any(
        Path(f"{database}{suffix}").exists() for suffix in ("-wal", "-journal")
    ):
        raise ValueError("Требуется закреплённый самостоятельный снимок craftbeer.")
    with closing(sqlite3.connect(database.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
        if db.execute("PRAGMA integrity_check").fetchall() != [("ok",)]:
            raise ValueError("Повреждён SQLite-снимок.")
        tables = dict(db.execute("SELECT name, sql FROM sqlite_schema WHERE type = 'table' ORDER BY name"))
        row_counts = {name: db.execute(f'SELECT COUNT(*) FROM "{name}"').fetchone()[0]
                      for name in ("beers", "breweries")}
    validators = {name: Draft202012Validator(load(schemas / f"{name}.schema.json"))
                  for name in ("public_task", "private_task", "run_manifest")}
    report = load(replay / "evaluation.json")
    questions, references = (load(FIXTURES / f"{name}.json") for name in ("questions", "reference"))
    if (report["database"]["sha256"] != REVISION or report["checks"].keys() != questions.keys()
            or not all(report["checks"].values())):
        raise ValueError("Требуется завершённая проверка всех вопросов на закреплённом снимке.")

    output.mkdir(parents=True, exist_ok=False)
    tools_hash = fingerprint(tool_schemas(True, sql_only=True))
    world = {
        "world_id": "bird-train-craftbeer",
        "role": "training_candidate",
        "source_lineage": {"dataset": "BIRD Train", "mirror_file": SOURCE, "official_bytes_verified": False},
        "sqlite_sha256": REVISION,
        "sqlite_profile": {"sqlite_version": sqlite3.sqlite_version, "integrity_check": "ok",
                           "tables": tables, "row_counts": row_counts},
        "tool_contract_sha256": tools_hash,
        "contamination_status": "pending_source_lineage_and_content_check",
    }
    world_hash = write(output / "public/world.json", world)
    write(output / "private/replay-config.json", {"episode": report["config"], "code": report["code"]})
    public_hashes = {}
    private_hashes = {}
    for task_id, question in questions.items():
        base = f"tasks/{task_id}"
        public = {
            "schema_version": "0.1", "task_id": task_id, "world_id": world["world_id"],
            "world_manifest_sha256": world_hash, "question": question, "language": "en",
            "tool_contract_sha256": tools_hash, "allowed_tool_names": ["sql"],
            "answer_mode": "structured_answer",
            "limits": {"max_tool_calls": 1, "max_output_tokens": report["config"]["max_output_tokens"],
                       "wall_time_seconds": int(report["config"]["rollout_timeout_seconds"])},
        }
        validators["public_task"].validate(public)
        public_hashes[task_id] = write(output / f"public/{base}.json", public)

        episode = load(replay / f"private/episodes/{task_id}.json")
        actions = [action for step in episode["trajectory"] for action in step["actions"]]
        action, = actions
        evidence = action["result"]
        expected, = references[task_id]
        if (episode["task_id"] != task_id or episode["task"]["question"] != question
                or episode["task"]["corpus_revision"] != REVISION
                or episode["stop_reason"] != "finished" or action["name"] != "sql" or not evidence["ok"]
                or evidence["truncated"] or evidence["rows"] != [[int(expected)]]):
            raise ValueError(f"Траектория не подтверждает эталон задачи {task_id}.")
        result_uri = f"private/{base}.result.json"
        result_hash = write(output / result_uri, evidence)
        trace_uri = f"private/{base}.trajectory.json"
        trace_hash = write(output / trace_uri, episode)
        validation_uri = f"private/{base}.validation.json"
        validation_hash = write(output / validation_uri, {"sql_replay_matches_reference": True})
        private = {
            "schema_version": "0.1", "task_id": task_id, "public_task_sha256": public_hashes[task_id],
            "family_id": "craftbeer-manual-replay", "split": "fit",
            "dependency_source_ids": [world["world_id"]],
            "rubric": [{
                "criterion_id": "count", "description": "Возвращено точное число записей по вопросу.",
                "verification_type": "numeric",
                "expected": {"value_decimal": expected, "unit": "count",
                             "absolute_tolerance_decimal": "0", "relative_tolerance_decimal": "0"},
                "evidence_ids": ["sql-result"], "depends_on": [], "weight": 1, "essential": True,
                "grading_rule_revision": "craftbeer-exact-count-v1",
            }],
            "evidence": [{
                "evidence_id": "sql-result", "source_kind": "sql", "world_manifest_sha256": world_hash,
                "source_artifact_uri": SOURCE, "source_sha256": REVISION,
                "query": json.loads(action["arguments"])["query"],
                "result_artifact_uri": result_uri, "result_sha256": result_hash,
                "comparison_semantics": "scalar", "result_is_complete": True,
            }],
            "reference_trajectory_uri": trace_uri, "reference_trajectory_sha256": trace_hash,
            "validation": {"status": "candidate", "solvability": "replay_verified",
                           "report_uri": validation_uri, "report_sha256": validation_hash,
                           "verifier_revision": "craftbeer-local-replay-v1"},
            "generation": {"run_id": "craftbeer-manual-questions-v1", "teacher_model_id": "manual",
                           "teacher_revision": None, "prompt_sha256": digest_file(FIXTURES / "questions.json"),
                           "budget_record_uri": "private/replay-ledger.sqlite"},
        }
        validators["private_task"].validate(private)
        private_hashes[task_id] = write(output / f"private/{base}.json", private)

    with closing(sqlite3.connect(replay.resolve().joinpath("ledger.sqlite").as_uri() + "?mode=ro",
                                 uri=True)) as ledger:
        run_id, signature = ledger.execute("SELECT run_id, signature FROM run").fetchone()
        completed = ledger.execute("SELECT COUNT(*) FROM attempts WHERE status = 'completed'").fetchone()[0]
        uncertain = ledger.execute("SELECT COUNT(*) FROM attempts WHERE status = 'uncertain'").fetchone()[0]
        if completed != len(questions):
            raise ValueError("Ledger не подтверждает завершение всех задач.")
        ledger_uri = "private/replay-ledger.sqlite"
        with closing(sqlite3.connect(output / ledger_uri)) as snapshot:
            ledger.backup(snapshot)
    dataset_hash = write(output / "private/dataset.json", {"public": public_hashes, "private": private_hashes,
                                                            "status": "engineering_candidate"})
    artifacts = [{"uri": path.relative_to(output).as_posix(), "sha256": digest_file(path),
                  "size_bytes": path.stat().st_size} for path in sorted(output.rglob("*")) if path.is_file()]
    manifest = {
        "schema_version": "0.1", "run_id": run_id, "run_signature_sha256": signature, "status": "completed",
        "harness_commit": report["code"]["commit"],
        "config_sha256": fingerprint(report["config"]), "dataset_manifest_sha256": dataset_hash,
        "world_manifest_hashes": [world_hash], "actor_model_id": report["model"], "actor_model_revision": None,
        "provider_seed_supported": None, "method": "baseline", "adaptation_seed": None, "inference_repeat": 0,
        "adaptation_artifact_sha256": None, "planned_task_count": len(questions),
        "completed_logical_episode_count": completed, "uncertain_attempt_count": uncertain,
        "usage_ledger_uri": ledger_uri, "artifacts": artifacts, "analysis_plan_sha256": digest_file(DESIGN / "DESIGN.md"),
    }
    validators["run_manifest"].validate(manifest)
    write(output / "private/run.json", manifest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, required=True)
    parser.add_argument("--replay", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--schemas", type=Path, default=DESIGN / "contracts")
    args = parser.parse_args()
    export(args.db, args.replay, args.output, args.schemas)
