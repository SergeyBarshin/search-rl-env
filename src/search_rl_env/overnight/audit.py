"""Проверка сохранённых трасс без сети и без загрузки закрытых меток."""

import json
from collections import Counter
from pathlib import Path

from . import run
from .matrix import inventory, DEST, snapshots


def interrupted_tool(trace, tools, ops):
    """Тайм-аут после начала последнего вызова, до выдачи наблюдения инструментом."""
    history = trace["history"]
    if trace.get("error") != "rollout_timeout" or len(history) < 2:
        return False
    last = history[-1]
    if last["role"] != "tool" or not last.get("tool_call_id"):
        return False
    try:
        payload = json.loads(last["content"])
    except (ValueError, TypeError):
        return False
    if not isinstance(payload, dict) or payload.get("ok") is not False:
        return False
    if (payload.get("error") or {}).get("code") != "rollout_timeout":
        return False
    if not any(call["id"] == last["tool_call_id"] for msg in history if msg["role"] == "assistant"
               for call in msg.get("tool_calls") or []):
        return False
    return (sum(t.get("origin") != "initial_search" for t in tools) == sum(m["role"] == "tool" for m in history[:-1])
            and all(op["call"] <= len(tools)+1 for op in ops))


def validate(record, spec):
    row, trace = record["row"], record["trace"]
    failures = []

    def check(condition, name):
        if not condition:
            failures.append(name)

    check(run.digest(spec) == row["protocol"], "protocol")
    check(run.digest(trace["schemas"]) == spec["schemas"][row["mode"]], "schema")
    check(trace["history"][0]["content"] == spec["prompt"], "prompt")
    inputs = json.loads(trace["history"][1]["content"])
    check(
        set(inputs)
        <= {"question", "task_id", "language", "corpus_id", "corpus_revision", "max_turns_including_finish", "answer_format"},
        "public_task",
    )
    check(inputs.get("answer_format") == spec.get("answer_format"), "answer_format")
    check(inputs["task_id"] == row["task_id"], "task_id")
    check(all(c.get("model", spec["model"]) == spec["model"] for c in trace["calls"]), "model")
    check(len(trace["calls"]) == row["llm_calls"], "calls")
    for call in trace["calls"]:
        check(call["context_hash"] == run.digest(trace["history"][: call["messages"]]), "context_hash")
    if row["answer"]:
        check(trace["history"][-1].get("content", "").strip() == row["answer"], "answer")
    tools = [e for e in trace["events"] if e["kind"] == "tool"]
    ops = [e for e in trace["events"] if e["kind"] == "operation"]
    check(len(ops) == row["operations"], "operation_counter")
    check(len(tools) == row["tool_calls"] or (
        len(tools)+1 == row["tool_calls"] and interrupted_tool(trace, tools, ops)
    ), "tool_counter")
    check(sum(e["candidates"] for e in ops) == row["candidates"], "candidate_counter")
    check(sum(e["name"] != "search_corpus" for e in ops) == row["reads"], "reads")
    check(sum(e.get("payload_chars", len(e["observation"])) for e in tools) == row["output_chars"], "output_chars")
    check(
        all(row[k] <= spec["limits"][k] for k in ("operations", "candidates", "reads", "output_chars")),
        "limits",
    )
    initial = [t for t in tools if t.get("origin") == "initial_search"]
    check(len(initial) == int(bool(spec.get("initial_search"))), "initial_count")
    if initial:
        check(bool(ops) and ops[0].get("origin") == "initial_search" and ops[0]["name"] == "search_corpus"
              and ops[0]["arguments"] == {"query": inputs["question"]} and not ops[0]["overrides"],
              "initial_operation")
        check(tools[0] == initial[0] and initial[0]["call"] == 1 and initial[0]["name"] == "search_corpus",
              "initial_order")
        messages = trace["history"]
        check(len(messages) > 2 and messages[2]["role"] == "user"
              and json.loads(messages[2]["content"]) == {"initial_search":json.loads(initial[0]["observation"])}
              and all(c["messages"] >= 3 for c in trace["calls"]), "initial_observation")
    if spec.get("require_followup") and row["answer"]:
        check(any(t.get("origin") is None and not t["error"] and t["shown_ids"]
                  and any(hit["text"].strip() for hit in json.loads(t["observation"]).get("result", []))
                  and any(m["role"] == "tool" and m["content"] == t["observation"]
                          for m in trace["history"][:trace["calls"][-1]["messages"]])
                  for t in tools), "missing_followup")
    check(all((t["name"] == "python") == (row["mode"] == "C") for t in tools if t not in initial), "tool_set")
    check(not any(row["overrides"]) or row["mode"] != "A", "fixed_defaults")
    ids = {hit["document_id"] for op in ops for hit in op["rows"]}
    check(ids == set(row["backend_ids"]), "backend")
    known = all(e["shown_ids"] is not None for e in tools)
    visible = sorted({x for e in tools for x in e["shown_ids"]}) if known else None
    check(row["shown_ids"] == visible, "visible")
    check(visible is None or ids.issuperset(visible), "visibility_subset")
    if row["answer"]:
        check(row["final_context_ids"] == visible, "final_context")
    outputs = [m["content"] for m in trace["history"] if m["role"] == "tool"]
    check(all(e["observation"] in outputs for e in tools if e not in initial), "returned")
    for field in ("prompt_tokens", "completion_tokens", "cost"):
        values = [c.get("raw", {}).get(field) for c in trace["calls"]]
        expected = sum(values) if values and None not in values else None
        check(
            expected
            == row[{"prompt_tokens": "input_tokens", "completion_tokens": "output_tokens"}.get(field, field)],
            field,
        )
    return failures


def audit():
    manifests = {}
    for path in snapshots():
        spec = run.load(path.parent / "manifest.json")["protocol"]
        manifests[run.digest(spec)] = spec
    failed, counts = [], Counter()
    for row in inventory():
        if row["status"] in ("completed", "error"):
            issues = validate(run.load(Path(row["trace"])), manifests[row["protocol"]])
            counts[row["benchmark"] + "-" + row["mode"]] += 1
            if issues:
                failed.append(dict(trace=row["trace"], issues=issues))
    result = dict(checked=sum(counts.values()), groups=dict(counts), failed=failed)
    run.write(DEST / "audit.json", result)
    print(result["checked"], "проверено,", len(failed), "расхождений")
    return failed


if __name__ == "__main__":
    raise SystemExit(int(bool(audit())))
