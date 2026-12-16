"""Command-line interface: query, evaluate, download-edgar.

Examples:
    python -m finrag query "What was the CET1 ratio?" --corpus data/sample
    python -m finrag query "How does Travelers describe catastrophe risk?" \\
        --corpus data/edgar --retriever hybrid --chunking section
    python -m finrag evaluate --corpus data/edgar \\
        --queries data/eval/queries_edgar.json --retriever bm25
    python -m finrag download-edgar --companies TRV AFL MET ALL
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .chunking import STRATEGIES
from .evaluation import evaluate_retrieval, load_labeled_queries
from .pipeline import RAGPipeline
from .retrievers import RETRIEVERS


def _add_corpus_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--corpus", required=True, help="directory of .md/.txt documents")
    parser.add_argument("--retriever", choices=RETRIEVERS, default="tfidf")
    parser.add_argument("--chunking", choices=STRATEGIES, default="sentence")
    parser.add_argument("--max-chars", type=int, default=900)


def _cmd_query(args: argparse.Namespace) -> int:
    pipeline = RAGPipeline(
        retriever=args.retriever, chunking=args.chunking, max_chars=args.max_chars
    )
    stats = pipeline.ingest_directory(args.corpus)
    response = pipeline.query(args.question, top_k=args.top_k)
    print(f"Indexed {stats['documents']} documents / {stats['chunks']} chunks "
          f"({args.retriever} retrieval, {args.chunking} chunking)")
    print(f"\nQ: {args.question}\n")
    print(response.answer)
    print(f"\nAbstained: {response.abstained}  "
          f"Groundedness: {response.grounding.groundedness:.2f}  "
          f"Citations: {response.citations}")
    for passage in response.passages:
        print(f"  [{passage.score:.3f}] {passage.chunk.chunk_id} "
              f"({passage.chunk.section or 'preamble'})")
    return 0


def _cmd_evaluate(args: argparse.Namespace) -> int:
    pipeline = RAGPipeline(
        retriever=args.retriever, chunking=args.chunking, max_chars=args.max_chars
    )
    stats = pipeline.ingest_directory(args.corpus)
    queries = load_labeled_queries(args.queries)
    report: dict = {"corpus": stats, "retriever": args.retriever, "chunking": args.chunking}
    for level in ("document", "section"):
        metrics = evaluate_retrieval(pipeline.index, queries, ks=(1, 3, 5, 10), level=level)
        report[level] = {
            "n_queries": metrics.n_queries,
            "n_unanswerable": metrics.n_unanswerable,
            "recall_at_k": {str(k): round(v, 4) for k, v in metrics.recall_at_k.items()},
            "ndcg_at_k": {str(k): round(v, 4) for k, v in metrics.ndcg_at_k.items()},
            "mean_reciprocal_rank": round(metrics.mean_reciprocal_rank, 4),
        }
    print(json.dumps(report, indent=2))
    return 0


def _cmd_download_edgar(args: argparse.Namespace) -> int:
    from .edgar import download_corpus

    try:
        manifest = download_corpus(args.companies, args.out, max_chars=args.max_chars)
    except Exception as exc:
        print(f"EDGAR download failed: {exc}", file=sys.stderr)
        return 1
    for row in manifest:
        print(f"{row['ticker']}: {row['file']} ({row['excerpt_chars']} chars)")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="finrag", description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    query_parser = subparsers.add_parser("query", help="ask one grounded question")
    query_parser.add_argument("question")
    query_parser.add_argument("--top-k", type=int, default=5)
    _add_corpus_args(query_parser)
    query_parser.set_defaults(func=_cmd_query)

    eval_parser = subparsers.add_parser("evaluate", help="retrieval metrics on labeled queries")
    eval_parser.add_argument("--queries", required=True)
    _add_corpus_args(eval_parser)
    eval_parser.set_defaults(func=_cmd_evaluate)

    edgar_parser = subparsers.add_parser("download-edgar", help="fetch SEC EDGAR 10-K excerpts")
    edgar_parser.add_argument("--companies", nargs="+", default=["TRV", "AFL", "MET", "ALL"])
    edgar_parser.add_argument("--max-chars", type=int, default=20000)
    edgar_parser.add_argument("--out", default="data/edgar")
    edgar_parser.set_defaults(func=_cmd_download_edgar)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
