"""Локальная проверка статического харнесса на снимке SQLite craftbeer."""

import argparse
import asyncio
from contextlib import closing
import fcntl
from importlib.metadata import version
import json
from pathlib import Path
import sqlite3
import subprocess
from uuid import uuid4

from search_rl_env.agent import RolloutRunner, save_episode
from search_rl_env.agent.tools import tool_schemas
from search_rl_env.contracts import AgentTask, EpisodeConfig, EpisodeResult
from search_rl_env.contracts.types import ModelResponse, StopReason, Usage
from search_rl_env.environment.rewards import score_episode
from search_rl_env.search.local import SQLiteSnapshot, digest_file, fingerprint

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "craftbeer"
ROOT = FIXTURES.parents[2]
REVISION = "127bad8fbd45772d66f81aa3935e5b957eaeccce104ec3e933ff156efea168ea"
SOURCE = (
    "https://huggingface.co/datasets/prem-research/birdbench/resolve/"
    "4d033eb86e648b20a6cad11fe1c51b46cc0e185d/train/train_databases/craftbeer/craftbeer.sqlite"
)
QUERIES = {
    "missing-abv": "SELECT COUNT(*) FROM beers WHERE abv IS NULL",
    "known-abv-missing-ibu": "SELECT COUNT(*) FROM beers WHERE ibu IS NULL AND abv IS NOT NULL",
    "sixteen-ounces": "SELECT COUNT(*) FROM beers WHERE ounces = 16",
    "strong-and-bitter": "SELECT COUNT(*) FROM beers WHERE abv >= 0.08 AND ibu >= 80",
    "colorado-breweries": "SELECT COUNT(*) FROM breweries WHERE state = 'CO'",
    "oregon-cities": "SELECT COUNT(DISTINCT city) FROM breweries WHERE state = 'OR'",
    "california-twelve-ounces": (
        "SELECT COUNT(*) FROM beers JOIN breweries ON beers.brewery_id = breweries.id "
        "WHERE breweries.state = 'CA' AND beers.ounces = 12"
    ),
    "witbier-breweries": (
        "SELECT COUNT(*) FROM breweries AS b WHERE EXISTS "
        "(SELECT 1 FROM beers WHERE brewery_id = b.id AND style = 'Witbier')"
    ),
    "breweries-without-beers": (
        "SELECT COUNT(*) FROM breweries AS b WHERE NOT EXISTS (SELECT 1 FROM beers WHERE brewery_id = b.id)"
    ),
    "breweries-with-ten-beers": (
        "SELECT COUNT(*) FROM breweries AS b "
        "WHERE (SELECT COUNT(*) FROM beers WHERE brewery_id = b.id) >= 10"
    ),
}


class CraftbeerReplayModel:
    metadata = {"adapter": "scripted", "model": "craftbeer-replay-v1"}

    def __init__(self, query: str):
        self.query = query

    async def complete(self, messages, *, tools, max_output_tokens, seed):
        result = next((message for message in reversed(messages) if message["role"] == "tool"), None)
        usage = Usage(prompt_tokens=0, completion_tokens=0, total_tokens=0, cost=0.0)
        if result is None:
            return ModelResponse(
                message={"role": "assistant", "content": None, "tool_calls": [{
                    "id": "craftbeer-sql",
                    "type": "function",
                    "function": {"name": "sql", "arguments": json.dumps({"query": self.query})},
                }]},
                finish_reason="tool_calls",
                usage=usage,
            )
        table = json.loads(result["content"])
        rows = table.get("rows")
        if table.get("ok") and not table.get("truncated") and rows and len(rows) == 1 and len(rows[0]) == 1:
            answer = str(rows[0][0])
        else:
            answer = "SQL did not return one scalar."
        return ModelResponse(
            message={"role": "assistant", "content": answer}, finish_reason="stop", usage=usage,
        )


async def run(database: Path, output: Path) -> int:
    questions = json.loads((FIXTURES / "questions.json").read_text(encoding="utf-8"))
    if questions.keys() != QUERIES.keys():
        raise ValueError("ID вопросов и сценариев должны совпадать.")
    config = EpisodeConfig(max_steps=2, finish_on_last_step=True, max_output_tokens=512,
                           rollout_timeout_seconds=10.0)
    sql = SQLiteSnapshot(database, "craftbeer", REVISION)
    try:
        output.mkdir(parents=True, exist_ok=True)
        with (output / ".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return await run_locked(output, questions, config, sql)
    finally:
        await sql.aclose()


async def run_locked(output, questions, config, sql):
    task_ids = list(questions)
    source = ROOT / "src/search_rl_env"
    code = {
        "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "python_sources": {path.relative_to(ROOT).as_posix(): digest_file(path)
                           for path in sorted(source.rglob("*.py"))},
        "replay_sha256": digest_file(Path(__file__)),
        "openai_agents_version": version("openai-agents"),
        "openai_version": version("openai"),
    }
    signature = fingerprint({
        "db_sha256": REVISION, "config": config.model_dump(mode="json"),
        "questions_in_order": list(questions.items()), "queries": QUERIES,
        "tool_schemas": tool_schemas(True, sql_only=True),
        "code": code,
        "references_sha256": digest_file(FIXTURES / "reference.json"),
    })
    paths = {}
    with closing(sqlite3.connect(output / "ledger.sqlite")) as ledger:
        ledger.executescript("""
            CREATE TABLE IF NOT EXISTS run (
                singleton INTEGER PRIMARY KEY CHECK (singleton = 1),
                run_id TEXT NOT NULL, signature TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS attempts (
                attempt_id TEXT PRIMARY KEY, task_id TEXT NOT NULL,
                status TEXT NOT NULL CHECK (status IN ('running', 'uncertain', 'completed', 'failed')),
                started_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                finished_at TEXT, episode_json TEXT
            );
            CREATE UNIQUE INDEX IF NOT EXISTS one_completed_attempt
                ON attempts(task_id) WHERE status = 'completed';
        """)
        with ledger:
            ledger.execute("INSERT OR IGNORE INTO run VALUES (1, ?, ?)", (uuid4().hex, signature))
            stored_signature, = ledger.execute("SELECT signature FROM run").fetchone()
            if stored_signature != signature:
                raise ValueError("Каталог прогона принадлежит другой конфигурации.")
            ledger.execute("UPDATE attempts SET status = 'uncertain' WHERE status = 'running'")
        completed = dict(ledger.execute("SELECT task_id, episode_json FROM attempts WHERE status = 'completed'"))
        async with RolloutRunner(config=config, sql=sql, concurrency=1) as runner:
            for task_id in task_ids:
                if task_id in completed:
                    result = EpisodeResult.model_validate_json(completed[task_id])
                else:
                    task = AgentTask(
                        task_id=task_id, question=questions[task_id], language="en",
                        corpus_id="craftbeer", corpus_revision=REVISION,
                        answer_format="Return a single integer.",
                    )
                    attempt_id = uuid4().hex
                    with ledger:
                        ledger.execute("INSERT INTO attempts (attempt_id, task_id, status) VALUES (?, ?, 'running')",
                                       (attempt_id, task_id))
                    result = await runner.run(task, model=CraftbeerReplayModel(QUERIES[task_id]))
                    status = "failed" if result.stop_reason == StopReason.INFRASTRUCTURE_ERROR else "completed"
                    with ledger:
                        ledger.execute(
                            "UPDATE attempts SET status = ?, episode_json = ?, finished_at = CURRENT_TIMESTAMP "
                            "WHERE attempt_id = ?",
                            (status, result.model_dump_json(exclude={"reward"}), attempt_id),
                        )
                paths[task_id] = save_episode(result, output / "private" / "episodes" / f"{task_id}.json")
        uncertain = ledger.execute("SELECT COUNT(*) FROM attempts WHERE status = 'uncertain'").fetchone()[0]

    references = json.loads((FIXTURES / "reference.json").read_text(encoding="utf-8"))
    if references.keys() != questions.keys():
        raise ValueError("ID вопросов и эталонов должны совпадать.")
    checks = {}
    for task_id, path in paths.items():
        result = EpisodeResult.model_validate_json(path.read_bytes())
        score = score_episode(result, reference_answer=references[task_id])
        checks[task_id] = result.stop_reason == StopReason.FINISHED and result.sql_calls == 1 and score == 1.0
    summary = {
        "model": CraftbeerReplayModel.metadata["model"],
        "database": {"id": "craftbeer", "sha256": REVISION, "source": SOURCE},
        "config": config.model_dump(mode="json"),
        "code": code,
        "reused": len(completed),
        "uncertain_attempts": uncertain,
        "passed": sum(checks.values()),
        "total": len(checks),
        "checks": checks,
    }
    (output / "evaluation.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Проверки SQLite и харнесса: {summary['passed']}/{summary['total']}. Артефакты: {output}")
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="Каталог нового или возобновляемого прогона")
    args = parser.parse_args()
    raise SystemExit(asyncio.run(run(args.db, args.output)))
