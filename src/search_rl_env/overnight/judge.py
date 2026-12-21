"""Изолированная оценка сохранённых ответов. Модель и поисковый индекс здесь не нужны."""

import argparse
import ast
import base64
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import subprocess
from tempfile import NamedTemporaryFile
import unicodedata

PRIVATE = Path("runs/overnight/private")
SOURCES = PRIVATE.parent / "sources"
BROWSE = "144cff8e35b5eaef7e526346aa60774a9deb941f"
TRUST = "074a7ac05ddf2e79ac31f96e225c069057ff1095"
SCORER = "046949032b0328319cc9a02663a759ec601d9402"
JUDGE = "Qwen/Qwen3-32B"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write(path, lines):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", dir=path.parent, delete=False, encoding="utf-8") as temp:
        for record in lines:
            print(json.dumps(record, ensure_ascii=False), file=temp)
    Path(temp.name).replace(path)


def read(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def download(name, filename):
    target = PRIVATE / filename
    if not target.exists():
        tmp = target.with_suffix(".partial")
        subprocess.run(["curl", "-fsSL", "--retry", "3", "-o", str(tmp),
                        f"https://huggingface.co/datasets/t-tech/TRuST/resolve/{TRUST}/{name}"], check=True)
        tmp.replace(target)
    return target


def decoder(benchmark):
    # Из закреплённого upstream берём только его штатную функцию чтения и константу.
    if benchmark == "browse":
        path = SOURCES / "browse/scripts_build_index/decrypt_dataset.py"
        expected = "d25c7565ee7c1d9c8ec37f610b1f67756db8f8924ac6b8175ffff6d261a0e32d"
        names, constant = ("derive_key", "decrypt_string"), "DEFAULT_CANARY"
    else:
        path = download("scripts/decrypt_benchmark.py", "trust_decoder.py")
        expected = "8d8eaa697b63e6d55403e6553c094cac2644821fbfa7cc8a3876ce0800b008cb"
        names, constant = ("_derive_key", "xor_decrypt"), "DEFAULT_CANARY_GUID"
    if digest(path) != expected:
        raise ValueError("Изменился исходный скрипт подготовки")
    tree = ast.parse(path.read_text())
    tree.body = [node for node in tree.body if
                 (isinstance(node, ast.FunctionDef) and node.name in names)
                 or (isinstance(node, ast.Assign) and getattr(node.targets[0], "id", None) == constant)]
    scope = dict(hashlib=hashlib, base64=base64)
    exec(compile(tree, str(path), "exec"), scope)
    return lambda field: scope[names[-1]](field, scope[constant])


def browse_records():
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem

    hub = HfFileSystem(token=False)
    for i in range(6):
        name = f"datasets/Tevatron/browsecomp-plus@{BROWSE}/data/test-{i:05d}-of-00006.parquet"
        with hub.open(name, "rb", block_size=512 * 1024) as stream:
            yield from pq.ParquetFile(stream).read(columns=["query_id", "query", "answer"]).to_pylist()


def prepare(benchmark):
    PRIVATE.mkdir(mode=0o700, parents=True, exist_ok=True)
    decode = decoder(benchmark)
    if benchmark == "browse":
        source = browse_records()
    else:
        archive = download("benchmark/data/trust_encrypted.jsonl", "trust_encrypted.jsonl")
        if digest(archive) != "8653dfdbf74ea36ff89aca605e9fdc163156d80203852ea57bbe805c0417de80":
            raise ValueError("TRuST QA не совпадает с LFS SHA-256")
        source = read(archive)
    rows = [dict(query_id=str(row["query_id"]), query=decode(row["query"]), answer=decode(row["answer"]))
            for row in source]
    if not rows or len(set(r["query_id"] for r in rows)) != len(rows) or any(not r["answer"] for r in rows):
        raise ValueError("Пустые ответы или повтор ID")
    from search_rl_env.evaluation.retrieval import read_questions
    public = (Path("runs/handoff/dima-full-h1/inputs/browse/input/queries.tsv") if benchmark == "browse"
              else Path("data/text-retrieval/trust/queries.tsv"))
    if public.exists():
        questions = read_questions(public)
        if questions != {r["query_id"]: r["query"] for r in rows}:
            raise ValueError("ID или текст не совпадает с входами агента")
    target = PRIVATE / f"{benchmark}.jsonl"
    write(target, rows)
    manifest = dict(count=len(rows), benchmark=benchmark, revision=BROWSE if benchmark == "browse" else TRUST,
                    sha256=digest(target), scorer=SCORER, judge=JUDGE)
    write(PRIVATE / f"{benchmark}.manifest.json", [manifest])
    references.cache_clear()
    return manifest


@lru_cache(maxsize=2)
def references(benchmark):
    path = PRIVATE / f"{benchmark}.jsonl"
    if digest(path) != json.loads((PRIVATE / f"{benchmark}.manifest.json").read_text())["sha256"]:
        raise ValueError("Изменился файл эталонов")
    return {r["query_id"]: r["answer"] for r in read(path)}


def normalize(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def exact_match(benchmark, task_id, answer):
    if benchmark not in ("browse", "trust") or not (PRIVATE / f"{benchmark}.jsonl").is_file():
        return None
    target = references(benchmark).get(str(task_id))
    return float(normalize(answer or "") == normalize(target)) if target else None


def key(row):
    fields = ("benchmark", "protocol", "model", "split", "mode", "budget", "repeat")
    identifier = hashlib.sha256(json.dumps([row.get(f) for f in fields]).encode()).hexdigest()[:16]
    stem = hashlib.sha256(json.dumps([str(row["task_id"]), row.get("answer"), row.get("backend_ids")],
                                     ensure_ascii=False).encode()).hexdigest()
    return row["benchmark"] + "-" + identifier, stem


def export(source, destination):
    destination.mkdir(parents=True, exist_ok=False)
    groups = {}
    seen = set()
    for row in read(source):
        name = row["benchmark"]
        if name not in ("browse", "trust") or row["status"] not in ("completed", "error"):
            continue
        group, stem = key(row)
        task = str(row["task_id"])
        if (group, task) in seen:
            raise ValueError("Повтор ID в одной конфигурации")
        seen.add((group, task))
        groups[group] = name
        answer = row.get("answer")
        record = dict(query_id=task, status=row["status"], metadata={"model": row["model"]},
                      retrieved_docids=list(dict.fromkeys(str(d) for d in row.get("backend_ids") or [])),
                      tool_call_counts={"all": row["tool_calls"]} if row.get("tool_calls") is not None else {},
                      result=[dict(type="output_text", output=answer)] if answer else [])
        write(destination / group / f"{stem}.json", [record])
    commands = []
    for group, name in sorted(groups.items()):
        script = SOURCES / ("browse/scripts_evaluation/evaluate_run.py" if name == "browse" else "trust_eval.py")
        qrels = (SOURCES / "browse/topics-qrels" if name == "browse" else Path("data/text-retrieval/trust"))
        commands.append(["python", str(script), "--input_dir", str(destination / group),
                         "--ground_truth", str(PRIVATE / f"{name}.jsonl"), "--qrel_evidence",
                         str(qrels / "qrel_evidence.txt"), "--eval_dir", str(PRIVATE / "evals"),
                         "--model", JUDGE, "--temperature", "0.7", "--top_p", "0.8", "--top_k", "20",
                         "--max_output_tokens", "4096"])
    write(destination / "commands.jsonl", commands)
    return dict(records=len(seen), commands=len(commands))


def import_verdict(row, directory):
    group, stem = key(row)
    paths = list(directory.glob(f"**/{group}/{stem}_eval.json"))
    if not paths:
        return None
    if len(paths) != 1:
        raise ValueError("Неоднозначный файл оценки")
    record = json.loads(paths[0].read_text())
    if (str(record["query_id"]) != str(row["task_id"]) or record["response"] != row["answer"]
            or record["model_info"]["judge_model"] != JUDGE):
        raise ValueError("Ответ, судья или ID не совпадают")
    verdict = record["judge_result"]
    if verdict.get("parse_error") or not isinstance(verdict.get("correct"), bool):
        return None
    return float(verdict["correct"])


def rescore(source, destination, evaluations=None):
    if source.resolve() == destination.resolve():
        raise ValueError("Сохраните пересчёт в отдельный файл")
    rows = list(read(source))
    scored = 0
    for row in rows:
        if row["benchmark"] not in ("browse", "trust") or row["status"] not in ("completed", "error"):
            continue
        row["scorer"] = "local_normalized_em" if evaluations is None else JUDGE
        row["judge_error"] = False
        if row["status"] == "error":
            row["quality"] = 0.0
        elif evaluations is None:
            row["quality"] = exact_match(row["benchmark"], row["task_id"], row.get("answer"))
        else:
            row["quality"] = import_verdict(row, evaluations)
            row["judge_error"] = row["quality"] is None
        scored += row["quality"] is not None
    write(destination, rows)
    return dict(rows=len(rows), scored=scored)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="action", required=True)
    subs.add_parser("prepare").add_argument("benchmark", choices=("browse", "trust"))
    for name in ("export", "rescore"):
        sub = subs.add_parser(name)
        sub.add_argument("source", type=Path)
        sub.add_argument("destination", type=Path)
        if name == "rescore":
            sub.add_argument("--evaluations", type=Path)
    args = vars(parser.parse_args())
    print(json.dumps({"prepare": prepare, "export": export, "rescore": rescore}[args.pop("action")](**args)))


if __name__ == "__main__":
    main()
