"""Сборка локального чанкового индекса из JSONL или снимка BrowseComp-Plus."""

import argparse
from contextlib import closing
from itertools import islice
import json
from pathlib import Path

from search_rl_env.search.agent_search import DEFAULT_CHUNK_CHARS, build_agent_snapshot
from search_rl_env.search.browsecomp_dense import load_dense_manifest

from serve_browsecomp_bm25 import load_manifest

KILT_CORPUS = "KILT-20190801-wikipedia-kilt-doc"
KILT_REVISION = "d4a1e7628f6f68c51dd2d764e62b7f8d"


def jsonl_documents(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def browsecomp_documents(root, jvm):
    import jpype

    index = root / "index/bm25"
    lexical = load_manifest(root / "bm25.json", index)
    dense = load_dense_manifest(root / "qwen-faiss", lexical)
    identifiers = json.loads((root / "qwen-faiss/docids.json").read_bytes())
    if len(identifiers) != dense["documents"] or len(set(identifiers)) != len(identifiers):
        raise ValueError("ID BrowseComp не соответствуют размеру корпуса.")
    jpype.startJVM("-Xmx2g", jvmpath=jvm, classpath=[str(root / "runtime/anserini-1.2.1-fatjar.jar")])
    searcher = jpype.JClass("io.anserini.search.SimpleSearcher")(str(index))
    try:
        for doc_id in identifiers:
            raw = searcher.doc_raw(doc_id)
            if raw is None:
                raise ValueError(f"Документ отсутствует в Lucene: {doc_id}")
            document = json.loads(str(raw))
            yield {"doc_id": doc_id, "text": document["contents"], "title": document.get("title") or "",
                   "language": "en"}
    finally:
        searcher.close()


def kilt_documents(root, jvm):
    import jpype

    indexes = list(root.glob("lucene-index.wikipedia-kilt-doc.*"))
    if len(indexes) != 1 or (root / "ready").read_text().strip() != KILT_REVISION:
        raise ValueError("Нужен проверенный снимок Lucene KILT 2019.")
    jpype.startJVM("-Xmx2g", jvmpath=jvm, classpath=[str(path) for path in sorted(root.glob("lucene-*.jar"))],
                   convertStrings=True)
    cls = jpype.JClass
    directory = cls("org.apache.lucene.store.FSDirectory").open(cls("java.nio.file.Paths").get(str(indexes[0])))
    try:
        reader = cls("org.apache.lucene.index.DirectoryReader").open(directory)
        try:
            if reader.numDocs() != 5_903_530:
                raise ValueError("Число статей KILT не соответствует снимку.")
            for leaf in reader.leaves():
                segment = leaf.reader()
                live = segment.getLiveDocs()
                for position in range(segment.maxDoc()):
                    if live is not None and not live.get(position):
                        continue
                    doc = segment.document(position)
                    raw = doc.get("raw")
                    document = json.loads(raw) if raw else {}
                    yield {"doc_id": doc.get("id"), "text": document.get("contents") or doc.get("contents"),
                           "title": document.get("wikipedia_title") or "", "language": "en"}
        finally:
            reader.close()
    finally:
        directory.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--input", type=Path)
    source.add_argument("--browsecomp", type=Path)
    source.add_argument("--kilt", type=Path)
    parser.add_argument("--jvm", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--corpus-id")
    parser.add_argument("--revision")
    parser.add_argument("--sample-documents", type=int, help="Собрать только первые N документов в отдельный корпус")
    parser.add_argument("--chunk-chars", type=int, default=DEFAULT_CHUNK_CHARS)
    args = parser.parse_args()
    if args.sample_documents is not None and args.sample_documents < 1:
        parser.error("--sample-documents должен быть положительным")
    if args.browsecomp:
        manifest = json.loads((args.browsecomp / "qwen-faiss/manifest.json").read_bytes())
        corpus_id = args.corpus_id or manifest["corpus_id"]
        revision = args.revision or manifest["corpus_revision"]
        documents = browsecomp_documents(args.browsecomp, args.jvm)
    elif args.kilt:
        corpus_id = args.corpus_id or KILT_CORPUS
        revision = args.revision or KILT_REVISION
        documents = kilt_documents(args.kilt, args.jvm)
    else:
        if not args.corpus_id:
            parser.error("--input требует --corpus-id")
        corpus_id, revision = args.corpus_id, args.revision
        documents = jsonl_documents(args.input)
    with closing(documents):
        if args.sample_documents:
            corpus_id = f"{corpus_id}-sample-{args.sample_documents}"
            revision = None
        rows = islice(documents, args.sample_documents) if args.sample_documents else documents
        result = build_agent_snapshot(rows, args.output, corpus_id=corpus_id,
                                      corpus_revision=revision, chunk_chars=args.chunk_chars)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
