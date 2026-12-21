"""HotpotQA FullWiki dev: раздельные вопросы, закрытые метки и снимок статей.

Для Stanford индекса нумеруем предложения в исходном порядке, начиная с нуля.
В запасном корпусе BEIR нет исходных границ предложений, поэтому там доступны
только Answer EM/F1 и метрики поиска документов. Поле context не читается.
"""

import argparse
import bz2
import csv
import hashlib
import io
import json
import re
import sqlite3
import string
import subprocess
import tarfile
from collections import Counter
from contextlib import closing
from urllib.parse import quote

from search_rl_env.search.agent_search import build_agent_snapshot
from search_rl_env.search.local import digest_file

from .standalone import ROOT, fixed_split

SOURCES = ROOT.parent / "sources"
DATA = ROOT / "hotpot"
DEV = "1908d6afbbead072334abe2965f91bd2709910ab"
BEIR = "a7e8bab212f5a89f9be1bc9b654aa6dfa317f32b"
DEV_SHA = "78933c0a31a5f7b420d4effdf4cd4eed573b28c6a3da6179dcf7a02b39e51d03"
BEIR_SHA = "23975eb1ce371778a38b49a4cc0ca23998b4e1979ee31d02b3032a3e0cd5d62e"
STANFORD_MD5 = "01edf64cd120ecc03a2745352779514c"
SCORER_SHA = "d35fc91a6db21d791dbdda11daf3856e9359f5701d54e3eefba20d88fecc02c0"


def fetch(source):
    """Загружает открытые файлы с проверкой хешей, не меняет готовые файлы."""
    SOURCES.mkdir(parents=True, exist_ok=True)
    hf = "https://huggingface.co/datasets"
    files = [("hotpot.parquet", f"{hf}/hotpotqa/hotpot_qa/resolve/{DEV}/fullwiki/validation-00000-of-00001.parquet",
              DEV_SHA, "sha256")]
    if source == "beir":
        files.append(("hotpot-beir.parquet", f"{hf}/BeIR/hotpotqa/resolve/{BEIR}/corpus/corpus-00000-of-00001.parquet",
                      BEIR_SHA, "sha256"))
    else:
        files.append(("wiki.tar.bz2", "https://nlp.stanford.edu/projects/hotpotqa/"
                      "enwiki-20171001-pages-meta-current-withlinks-abstracts.tar.bz2", STANFORD_MD5, "md5"))
    for name, url, expected, algorithm in files:
        path = SOURCES / name
        if not path.exists() or path.stat().st_size < {"hotpot.parquet": 28041820, "hotpot-beir.parquet": 975977704,
                                                      "wiki.tar.bz2": 1553565403}[name]:
            subprocess.run(["curl", "--fail", "--location", "--retry", "3", "--connect-timeout", "20",
                            "--continue-at", "-", "--output", str(path), url], check=True)
        with path.open("rb") as stream:
            checksum = hashlib.file_digest(stream, algorithm).hexdigest()
        if checksum != expected:
            raise ValueError(f"{name}: checksum mismatch, check existing download")
        print(name, checksum, flush=True)


def _parquet(path, columns):
    import pyarrow.parquet as pq

    with pq.ParquetFile(path) as table:
        for batch in table.iter_batches(columns=columns, use_threads=False, batch_size=2048):
            yield from batch.to_pylist()


def _id(title):
    return quote(title, safe="")


def _write(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def prepare():
    path = SOURCES / "hotpot.parquet"
    if digest_file(path) != DEV_SHA:
        raise ValueError("FullWiki dev checksum mismatch")
    DATA.mkdir(parents=True, exist_ok=True)
    ids = [row["id"] for row in _parquet(path, ["id"])]
    if len(set(ids)) != len(ids) or len(ids) != 7405:
        raise ValueError("Unexpected FullWiki dev IDs")
    _write(ROOT / "hotpot.json", fixed_split("hotpot", ids))
    with (DATA / "queries.tsv").open("w", newline="", encoding="utf-8") as questions:
        writer = csv.writer(questions, delimiter="\t")
        writer.writerow(["query_id", "query"])
        for row in _parquet(path, ["id", "question"]):
            writer.writerow([row["id"], row["question"]])
    private = DATA / "labels.tmp"
    with closing(sqlite3.connect(private)) as db, (DATA / "qrel_evidence.txt").open("w") as qrels:
        db.execute("DROP TABLE IF EXISTS labels")
        db.execute("CREATE TABLE labels (id TEXT PRIMARY KEY, answer TEXT, facts TEXT)")
        for row in _parquet(path, ["id", "answer", "supporting_facts"]):
            facts = row["supporting_facts"]
            pairs = list(zip(facts["title"], facts["sent_id"], strict=True))
            db.execute("INSERT INTO labels VALUES (?,?,?)", (row["id"], row["answer"], json.dumps(pairs)))
            for doc in sorted({_id(title) for title, _ in pairs}):
                print(row["id"], "0", doc, 1, file=qrels)
        db.commit()
    private.chmod(0o600)
    private.replace(DATA / "labels.sqlite")
    _write(DATA / "source.json", dict(
        revision=DEV, sha256=DEV_SHA, dataset="hotpotqa/hotpot_qa", split="fullwiki/validation",
        scorer="HotpotQA v1 compatible", reference_sha256=SCORER_SHA, document_id="URL-encoded title",
    ))
    print("HotpotQA FullWiki dev", len(ids), flush=True)


def _stanford(path):
    with tarfile.open(path, mode="r|bz2") as stream:
        for entry in stream:
            if not entry.isfile() or not entry.name.endswith(".bz2"):
                continue
            with stream.extractfile(entry) as compressed, bz2.BZ2File(compressed) as rows:
                for line in rows:
                    row = json.loads(line)
                    sentences = row["text"]
                    if not all(isinstance(s, str) for s in sentences):
                        raise ValueError("Expected HotpotQA abstract sentences")
                    yield row["title"], " ".join(f"[{i}] {s}" for i, s in enumerate(sentences))


def _documents(pairs, counters=None):
    for i, (title, text) in enumerate(pairs, 1):
        if i % 100000 == 0:
            print("articles", i, flush=True)
        # В BEIR встречаются пустые абзацы. Оставляем доступным только заголовок.
        if not text.strip():
            if counters is not None:
                counters["title_only"] += 1
            text = title
        yield dict(doc_id=_id(title), title=title, text=text)


def smoke_index():
    """Первые 20 тыс. статей, независимо от вопросов. Только технический тест."""
    import pyarrow.parquet as pq

    with (SOURCES / "hotpot-beir.parquet").open("rb") as stream:
        prefix = stream.read(36_000_000)
    if hashlib.sha256(prefix).hexdigest() != "ab9ec24b3f256e808b842e50a8b2a3dca982b19d5e4d8f524ae8212a3072b418":
        raise ValueError("Invalid BEIR source prefix")
    with (SOURCES / "hotpot-beir.parquet").open("rb") as stream:
        stream.seek(975912168)
        tail = stream.read(65536)
    if len(tail) != 65536:
        tail = (SOURCES / "hotpot-tail.bin").read_bytes()
    if hashlib.sha256(tail).hexdigest() != "2a3b55f56df61224e37db9e05ed39e160a33599b0cc676e43d3d77ad22c6a024":
        raise ValueError("Invalid BEIR source footer")

    class PartialDownload(io.RawIOBase):
        """Даёт Arrow доступ только к полученным байтам исходного parquet."""
        position = 0

        def readable(self):
            return True

        def seekable(self):
            return True

        def tell(self):
            return self.position

        def seek(self, offset, whence=0):
            self.position = (0, self.position, 975977704)[whence] + offset
            return self.position

        def read(self, size):
            start = self.position
            self.position += size
            if 975912168 <= start <= self.position <= 975977704:
                return tail[start - 975912168:self.position - 975912168]
            if 0 <= start <= self.position <= len(prefix):
                return prefix[start:self.position]
            raise OSError("Requested bytes have not arrived")

    with pq.ParquetFile(PartialDownload(), buffer_size=65536, pre_buffer=False) as table:
        batch = next(table.iter_batches(row_groups=[0], columns=["title", "text"],
                                        batch_size=20000, use_threads=False))
        pairs = ((row["title"], row["text"]) for row in batch.to_pylist())
        manifest = build_agent_snapshot(_documents(pairs), ROOT / "partial" / "hotpot.sqlite",
                                        corpus_id="hotpot-smoke", corpus_revision=f"BeIR/hotpotqa:{BEIR}:first20000")
        print(json.dumps(manifest), flush=True)


def index(source):
    target = ROOT / "hotpot.sqlite"
    if target.exists():
        raise FileExistsError(target)
    if source == "stanford":
        path = SOURCES / "wiki.tar.bz2"
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "md5").hexdigest() != STANFORD_MD5:
                raise ValueError("HotpotQA abstracts checksum mismatch")
        pairs = _stanford(path)
        revision = f"stanford-abstracts:{STANFORD_MD5}"
    elif source == "beir":
        path = SOURCES / "hotpot-beir.parquet"
        if digest_file(path) != BEIR_SHA:
            raise ValueError("BEIR HotpotQA checksum mismatch")
        pairs = ((row["title"], row["text"]) for row in _parquet(path, ["title", "text"]))
        revision = f"BeIR/hotpotqa:{BEIR}"
    else:
        raise ValueError("Unknown corpus")
    counters = {"title_only": 0}
    manifest = build_agent_snapshot(_documents(pairs, counters), target, corpus_id="hotpot", corpus_revision=revision)
    audit = {**manifest, **counters, "original_sentence_indices": source == "stanford",
             "file": str(path), "sha256": BEIR_SHA if source == "beir" else digest_file(path)}
    _write(ROOT / "hotpot-index.json", audit)
    print(json.dumps(audit), flush=True)


def _normalize(text):
    stripped = text.lower().translate(str.maketrans("", "", string.punctuation))
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", stripped).split())


def _harmonic(p, r):
    return 2 * p * r / (p + r) if p + r else 0.0


def _metrics(answer, gold, pairs, facts):
    guess, expected = _normalize(answer), _normalize(gold)
    special = {"yes", "no", "noanswer"}
    pred, target = Counter(guess.split()), Counter(expected.split())
    n = sum((pred & target).values())
    if guess != expected and (guess in special or expected in special):
        n = 0
    p, r = n / max(1, pred.total()), n / max(1, target.total())
    result = dict(em=float(guess == expected), f1=_harmonic(p, r),
                  sp_em=None, sp_f1=None, joint_em=None, joint_f1=None)
    if pairs is not None:
        predicted, support = set(map(tuple, pairs)), set(map(tuple, facts))
        correct = len(predicted & support)
        sp, sr = correct / max(1, len(predicted)), correct / max(1, len(support))
        exact = float(predicted == support)
        result.update(sp_em=exact, sp_f1=_harmonic(sp, sr), joint_em=result["em"] * exact,
                      joint_f1=_harmonic(p * sp, r * sr))
    return result


def _parse(answer):
    raw = re.sub(r"^\x60{3}(?:json)?\s*|\s*\x60{3}$", "", answer.strip())
    try:
        prediction = json.loads(raw)
    except ValueError:
        return raw, None
    if not isinstance(prediction, dict) or "answer" not in prediction:
        return raw, None
    pairs = prediction.get("sp")
    if not isinstance(pairs, list) or not all(
        isinstance(pair, list) and len(pair) == 2 and isinstance(pair[0], str) and type(pair[1]) is int
        for pair in pairs
    ):
        pairs = None
    return str(prediction["answer"]), pairs


def score(task_id, answer: str):
    with closing(sqlite3.connect(f"file:{DATA}/labels.sqlite?mode=ro", uri=True)) as db:
        row = db.execute("SELECT answer, facts FROM labels WHERE id=?", (task_id,)).fetchone()
    if row is None:
        raise KeyError(task_id)
    value, pairs = _parse(answer)
    if not (ROOT / "hotpot.sqlite").is_file():
        pairs = None
    if pairs is not None:
        with closing(sqlite3.connect(f"file:{ROOT}/hotpot.sqlite?mode=ro", uri=True)) as db:
            manifest = json.loads(db.execute("SELECT value FROM manifest").fetchone()[0])
        if manifest["corpus_revision"] != f"stanford-abstracts:{STANFORD_MD5}":
            pairs = None
    return _metrics(value, row[0], pairs, json.loads(row[1]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("fetch", "prepare", "index", "smoke-index"))
    parser.add_argument("--source", choices=("stanford", "beir"), default="stanford")
    args = parser.parse_args()
    if args.action == "fetch":
        fetch(args.source)
    elif args.action == "prepare":
        prepare()
    elif args.action == "smoke-index":
        smoke_index()
    else:
        index(args.source)
