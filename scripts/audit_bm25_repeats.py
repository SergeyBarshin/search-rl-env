"""Локальная проверка защиты от повторов на зафиксированных трассах."""
import json
from collections import Counter
from pathlib import Path

from search_rl_env.agent.repetition import RepetitionGuard


def inspect(trace):
    counts = Counter(episodes=1, calls=len(trace["calls"]))
    counts["capped_requests"] = sum(c["max_tokens"] is not None for c in trace["calls"])
    guard = RepetitionGuard()
    pending, tools = {}, []
    for message in trace["history"]:
        if message["role"] == "assistant":
            pending = {c["id"]: c["function"] for c in message.get("tool_calls") or []}
            tools = []
        if message["role"] == "tool":
            f = pending.pop(message["tool_call_id"])
            tools.append((f["name"], f["arguments"], message["content"]))
            if not pending:
                status = guard.observe(tools)
                if status:
                    counts[status] = 1
    ops = [e for e in trace["events"] if e["kind"] == "operation"]
    keys = [json.dumps([o["name"], o["arguments"], o["params"]], sort_keys=True) for o in ops]
    counts.update(operations=len(keys), duplicates=len(keys)-len(set(keys)))
    return counts


def main():
    report = {}
    for folder in ("overnight", "overnight-v2", "overnight-v4"):
        counts = Counter()
        for path in (Path("runs") / folder / "agent").glob("*/*/checkpoints/*.json"):
            saved = json.loads(path.read_text())
            if saved["row"]["split"] == "evaluation":
                counts.update(inspect(saved["trace"]))
        report[folder] = dict(counts)
    content = json.dumps(report, indent=2)
    print(content)
    Path("runs/overnight-v4/repetition.json").write_text(content + "\n")


if __name__ == "__main__":
    main()
