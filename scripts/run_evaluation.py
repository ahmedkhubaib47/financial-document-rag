"""Full evaluation: retrievers x chunking strategies x corpora.

Runs, for the synthetic corpus (``data/sample``) and — when present —
the public SEC EDGAR corpus (``data/edgar``, see
``scripts/download_edgar.py``):

* retrieval metrics (Recall@k, Precision@k, HitRate@k, nDCG@k, MRR)
  at document and section level for every chunking strategy
  (fixed/sentence/section) and retriever (tfidf/bm25/hybrid);
* abstention threshold sweeps (coverage vs accuracy) per retriever;
* end-to-end groundedness/abstention of the default pipeline;
* indexing/query latency benchmarks, including a replicated-corpus
  scaling run (duplicated chunks, labeled as such).

Writes ``results/evaluation.json``, ``results/summary.md`` and SVG
figures under ``results/figures/`` (figures require matplotlib, see
``requirements-dev.txt``; without it the numeric results still run).

Usage:
    python scripts/run_evaluation.py [--skip-benchmarks]
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from finrag.benchmark import benchmark_retriever, replicate_chunks  # noqa: E402
from finrag.chunking import STRATEGIES, chunk_corpus  # noqa: E402
from finrag.documents import Document, load_corpus  # noqa: E402
from finrag.evaluation import (  # noqa: E402
    abstention_sweep,
    evaluate_retrieval,
    load_labeled_queries,
)
from finrag.pipeline import RAGPipeline  # noqa: E402
from finrag.redaction import redact_sensitive  # noqa: E402
from finrag.retrievers import RETRIEVERS, make_retriever  # noqa: E402

CORPORA = [
    {
        "name": "synthetic",
        "label": "Synthetic corpus (fictional institutions)",
        "directory": ROOT / "data" / "sample",
        "queries": ROOT / "data" / "eval" / "queries.json",
        "provenance": "synthetic",
    },
    {
        "name": "edgar",
        "label": "SEC EDGAR 10-K excerpts (TRV, AFL, MET, ALL; FY2025)",
        "directory": ROOT / "data" / "edgar",
        "queries": ROOT / "data" / "eval" / "queries_edgar.json",
        "provenance": "public SEC filings (see data/edgar/manifest.json)",
    },
]


def redacted(documents: list[Document]) -> tuple[list[Document], dict[str, int]]:
    """Mirror pipeline ingestion: redact before chunking/indexing."""
    totals: dict[str, int] = {}
    out = []
    for doc in documents:
        result = redact_sensitive(doc.text)
        for label, count in result.counts.items():
            totals[label] = totals.get(label, 0) + count
        out.append(Document(doc.doc_id, doc.title, doc.source, result.text, doc.metadata))
    return out, totals


def metrics_dict(metrics) -> dict:
    return {
        "n_queries": metrics.n_queries,
        "n_unanswerable": metrics.n_unanswerable,
        "recall_at_k": {str(k): round(v, 4) for k, v in metrics.recall_at_k.items()},
        "precision_at_k": {str(k): round(v, 4) for k, v in metrics.precision_at_k.items()},
        "hit_rate_at_k": {str(k): round(v, 4) for k, v in metrics.hit_rate_at_k.items()},
        "ndcg_at_k": {str(k): round(v, 4) for k, v in metrics.ndcg_at_k.items()},
        "mean_reciprocal_rank": round(metrics.mean_reciprocal_rank, 4),
        "mean_top1_score": round(metrics.mean_top1_score, 4),
    }


def evaluate_corpus(config: dict, skip_benchmarks: bool) -> dict:
    documents, redactions = redacted(load_corpus(config["directory"]))
    queries = load_labeled_queries(config["queries"])
    report: dict = {
        "label": config["label"],
        "provenance": config["provenance"],
        "documents": len(documents),
        "document_chars": sum(len(d.text) for d in documents),
        "redactions_at_ingestion": redactions,
        "queries": {
            "answerable": sum(1 for q in queries if q.answerable),
            "unanswerable": sum(1 for q in queries if not q.answerable),
        },
        "grid": {},
        "abstention": {},
    }
    chunks_by_strategy = {}
    for strategy in STRATEGIES:
        chunks = chunk_corpus(documents, strategy=strategy)
        chunks_by_strategy[strategy] = chunks
        report["grid"][strategy] = {
            "n_chunks": len(chunks),
            "mean_chunk_chars": round(sum(len(c.text) for c in chunks) / len(chunks), 1),
            "retrievers": {},
        }
        for retriever in RETRIEVERS:
            index = make_retriever(retriever).fit(chunks)
            report["grid"][strategy]["retrievers"][retriever] = {
                level: metrics_dict(
                    evaluate_retrieval(index, queries, ks=(1, 3, 5, 10), level=level)
                )
                for level in ("document", "section")
            }
    for retriever in RETRIEVERS:
        index = make_retriever(retriever).fit(chunks_by_strategy["sentence"])
        report["abstention"][retriever] = [
            {
                "threshold": round(p.threshold, 4),
                "coverage": round(p.coverage, 4),
                "accuracy_answered": round(p.accuracy_answered, 4),
                "unanswerable_abstention_rate": round(p.unanswerable_abstention_rate, 4),
                "n_answered": p.n_answered,
            }
            for p in abstention_sweep(index, queries)
        ]
    # End-to-end default pipeline behavior.
    pipeline = RAGPipeline()
    pipeline.ingest(load_corpus(config["directory"]))
    grounded, abstained_ans, abstained_unans, cited_relevant, answered = [], 0, 0, 0, 0
    examples = []
    for query in queries:
        response = pipeline.query(query.question, top_k=5)
        grounded.append(response.grounding.groundedness)
        if query.answerable:
            abstained_ans += int(response.abstained)
            if not response.abstained:
                answered += 1
                cited_relevant += int(bool(set(response.citations) & set(query.relevant_doc_ids)))
        else:
            abstained_unans += int(response.abstained)
        if len(examples) < 3 and query.answerable:
            examples.append(
                {"question": query.question, "answer": response.answer,
                 "citations": response.citations}
            )
    report["end_to_end_default_tfidf_sentence"] = {
        "mean_groundedness": round(sum(grounded) / len(grounded), 4),
        "abstentions_answerable": abstained_ans,
        "abstentions_unanswerable": abstained_unans,
        "citation_accuracy_answered": round(cited_relevant / answered, 4) if answered else 0.0,
        "examples": examples,
    }
    if not skip_benchmarks:
        questions = [q.question for q in queries]
        report["benchmarks"] = {
            retriever: asdict(
                benchmark_retriever(retriever, chunks_by_strategy["sentence"], questions, repeats=5)
            )
            for retriever in RETRIEVERS
        }
    return report


def scaling_benchmark(chunks, questions: list[str]) -> dict:
    """Query latency vs index size on replicated (duplicated) chunks."""
    out = {}
    for target in (500, 2000, 5000):
        replicated = replicate_chunks(chunks, target)
        out[str(target)] = {
            retriever: asdict(benchmark_retriever(retriever, replicated, questions[:15], repeats=5))
            for retriever in RETRIEVERS
        }
    return out


def make_figures(report: dict, figures_dir: Path) -> list[str]:
    try:
        import matplotlib

        matplotlib.use("Agg")
        matplotlib.rcParams["svg.fonttype"] = "none"
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed; skipping figures (see requirements-dev.txt)")
        return []
    figures_dir.mkdir(parents=True, exist_ok=True)
    written = []
    corpora = [name for name in ("synthetic", "edgar") if name in report["corpora"]]

    # 1. Section-level Recall@5 / MRR by retriever (sentence chunking).
    fig, axes = plt.subplots(1, len(corpora), figsize=(5.2 * len(corpora), 3.6), squeeze=False)
    for ax, name in zip(axes[0], corpora):
        grid = report["corpora"][name]["grid"]["sentence"]["retrievers"]
        x = range(len(RETRIEVERS))
        ax.bar([i - 0.2 for i in x], [grid[r]["section"]["recall_at_k"]["5"] for r in RETRIEVERS],
               width=0.4, label="Recall@5 (section)")
        ax.bar([i + 0.2 for i in x], [grid[r]["section"]["mean_reciprocal_rank"] for r in RETRIEVERS],
               width=0.4, label="MRR (section)")
        ax.set_xticks(list(x), [r.upper() for r in RETRIEVERS])
        ax.set_ylim(0, 1.05)
        ax.set_title(name)
        ax.legend(fontsize=8)
    fig.suptitle("Retrieval quality by retriever (sentence chunking)")
    fig.tight_layout()
    path = figures_dir / "retrieval_comparison.svg"
    fig.savefig(path, format="svg")
    plt.close(fig)
    written.append(str(path.relative_to(ROOT)))

    # 2. Chunking comparison: section-level MRR per strategy x retriever.
    fig, axes = plt.subplots(1, len(corpora), figsize=(5.2 * len(corpora), 3.6), squeeze=False)
    for ax, name in zip(axes[0], corpora):
        for retriever in RETRIEVERS:
            values = [
                report["corpora"][name]["grid"][s]["retrievers"][retriever]["section"][
                    "mean_reciprocal_rank"
                ]
                for s in STRATEGIES
            ]
            ax.plot(STRATEGIES, values, marker="o", label=retriever.upper())
        ax.set_ylim(0, 1.05)
        ax.set_title(name)
        ax.set_ylabel("MRR (section level)")
        ax.legend(fontsize=8)
    fig.suptitle("Chunking strategy comparison")
    fig.tight_layout()
    path = figures_dir / "chunking_comparison.svg"
    fig.savefig(path, format="svg")
    plt.close(fig)
    written.append(str(path.relative_to(ROOT)))

    # 3. Abstention coverage vs accuracy.
    fig, axes = plt.subplots(1, len(corpora), figsize=(5.2 * len(corpora), 3.6), squeeze=False)
    for ax, name in zip(axes[0], corpora):
        for retriever in RETRIEVERS:
            points = [p for p in report["corpora"][name]["abstention"][retriever]
                      if p["n_answered"] > 0]
            ax.plot([p["coverage"] for p in points],
                    [p["accuracy_answered"] for p in points],
                    marker="o", label=retriever.upper())
        ax.set_xlabel("Coverage (answerable answered)")
        ax.set_ylabel("Accuracy of answered")
        ax.set_title(name)
        ax.legend(fontsize=8)
    fig.suptitle("Abstention threshold sweep (sentence chunking)")
    fig.tight_layout()
    path = figures_dir / "abstention_curves.svg"
    fig.savefig(path, format="svg")
    plt.close(fig)
    written.append(str(path.relative_to(ROOT)))

    # 4. Scaling latency (replicated chunks).
    if "scaling_replicated_chunks" in report:
        fig, ax = plt.subplots(figsize=(5.6, 3.6))
        scaling = report["scaling_replicated_chunks"]
        for retriever in RETRIEVERS:
            sizes = sorted(int(s) for s in scaling)
            ax.plot(sizes, [scaling[str(s)][retriever]["query_p50_ms"] for s in sizes],
                    marker="o", label=retriever.upper())
        ax.set_xlabel("Index size (chunks, replicated corpus)")
        ax.set_ylabel("Median query latency (ms)")
        ax.set_title("Query latency scaling (replicated EDGAR chunks)")
        ax.legend(fontsize=8)
        fig.tight_layout()
        path = figures_dir / "latency_scaling.svg"
        fig.savefig(path, format="svg")
        plt.close(fig)
        written.append(str(path.relative_to(ROOT)))
    return written


def summary_markdown(report: dict) -> str:
    lines = [
        "# Evaluation summary",
        "",
        "Generated by `python scripts/run_evaluation.py`. All numbers are measured",
        "outputs of that run; see `evaluation.json` for the full grid.",
        "",
    ]
    for name, corpus in report["corpora"].items():
        lines += [
            f"## {corpus['label']}",
            "",
            f"Provenance: {corpus['provenance']}. {corpus['documents']} documents, "
            f"{corpus['document_chars']:,} characters; "
            f"{corpus['queries']['answerable']} answerable + "
            f"{corpus['queries']['unanswerable']} unanswerable labeled queries. "
            "Redactions at ingestion: "
            + (
                ", ".join(
                    f"{kind.replace('_', ' ')} {count}"
                    for kind, count in corpus["redactions_at_ingestion"].items()
                )
                or "none"
            )
            + ".",
            "",
            "Section-level retrieval (hit = relevant document *and* section):",
            "",
            "| Chunking | Chunks | Retriever | Recall@1 | Recall@5 | Recall@10 | MRR | nDCG@5 |",
            "|---|---:|---|---:|---:|---:|---:|---:|",
        ]
        for strategy in STRATEGIES:
            grid = corpus["grid"][strategy]
            for retriever in RETRIEVERS:
                m = grid["retrievers"][retriever]["section"]
                lines.append(
                    f"| {strategy} | {grid['n_chunks']} | {retriever} | "
                    f"{m['recall_at_k']['1']:.3f} | {m['recall_at_k']['5']:.3f} | "
                    f"{m['recall_at_k']['10']:.3f} | {m['mean_reciprocal_rank']:.3f} | "
                    f"{m['ndcg_at_k']['5']:.3f} |"
                )
        e2e = corpus["end_to_end_default_tfidf_sentence"]
        lines += [
            "",
            f"End-to-end (default TF-IDF + sentence chunking): mean groundedness "
            f"{e2e['mean_groundedness']:.3f}; abstentions "
            f"{e2e['abstentions_answerable']}/{corpus['queries']['answerable']} answerable, "
            f"{e2e['abstentions_unanswerable']}/{corpus['queries']['unanswerable']} unanswerable; "
            f"citation accuracy among answered {e2e['citation_accuracy_answered']:.3f}.",
            "",
            "Abstention sweep (sentence chunking; threshold = minimum passage score; "
            "accuracy = cited passages include the labeled document/section):",
            "",
            "| Retriever | Threshold | Coverage | Accuracy (answered) | Unanswerable declined |",
            "|---|---:|---:|---:|---:|",
        ]
        for retriever in RETRIEVERS:
            for point in corpus["abstention"][retriever]:
                lines.append(
                    f"| {retriever} | {point['threshold']:.3f} | {point['coverage']:.3f} | "
                    f"{point['accuracy_answered']:.3f} | "
                    f"{point['unanswerable_abstention_rate']:.3f} |"
                )
        if "benchmarks" in corpus:
            lines += [
                "",
                "Latency (sentence chunking, shared development machine, min-of-repeats; comparative only):",
                "",
                "| Retriever | Chunks | Index (s) | Query mean (ms) | p50 (ms) | p95 (ms) | Queries/s |",
                "|---|---:|---:|---:|---:|---:|---:|",
            ]
            for retriever in RETRIEVERS:
                b = corpus["benchmarks"][retriever]
                lines.append(
                    f"| {retriever} | {b['n_chunks']} | {b['index_seconds']:.3f} | "
                    f"{b['query_mean_ms']:.2f} | {b['query_p50_ms']:.2f} | "
                    f"{b['query_p95_ms']:.2f} | {b['queries_per_second']:.0f} |"
                )
        lines.append("")
    if "scaling_replicated_chunks" in report:
        lines += [
            "## Latency scaling (replicated chunks)",
            "",
            "EDGAR sentence chunks duplicated with distinct identifiers to reach each index",
            "size; measures latency growth only, not retrieval quality.",
            "",
            "| Chunks | Retriever | Index (s) | Query p50 (ms) | Query p95 (ms) | Queries/s |",
            "|---:|---|---:|---:|---:|---:|",
        ]
        for size, per_retriever in report["scaling_replicated_chunks"].items():
            for retriever in RETRIEVERS:
                b = per_retriever[retriever]
                lines.append(
                    f"| {size} | {retriever} | {b['index_seconds']:.3f} | "
                    f"{b['query_p50_ms']:.2f} | {b['query_p95_ms']:.2f} | "
                    f"{b['queries_per_second']:.0f} |"
                )
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-benchmarks", action="store_true")
    args = parser.parse_args()

    report: dict = {"corpora": {}}
    for config in CORPORA:
        if not config["directory"].is_dir() or not any(config["directory"].glob("*.md")):
            print(f"Skipping {config['name']}: no corpus at {config['directory']} "
                  "(run scripts/download_edgar.py)")
            continue
        report["corpora"][config["name"]] = evaluate_corpus(config, args.skip_benchmarks)
        corpus = report["corpora"][config["name"]]
        print(f"{config['name']}: {corpus['documents']} docs, "
              f"{corpus['queries']['answerable']} answerable queries")
        for strategy in STRATEGIES:
            for retriever in RETRIEVERS:
                m = corpus["grid"][strategy]["retrievers"][retriever]["section"]
                print(f"  {strategy:9s} {retriever:7s} section Recall@5="
                      f"{m['recall_at_k']['5']:.3f} MRR={m['mean_reciprocal_rank']:.3f}")

    if not args.skip_benchmarks and "edgar" in report["corpora"]:
        documents, _ = redacted(load_corpus(ROOT / "data" / "edgar"))
        chunks = chunk_corpus(documents, strategy="sentence")
        questions = [q.question for q in load_labeled_queries(ROOT / "data/eval/queries_edgar.json")]
        report["scaling_replicated_chunks"] = scaling_benchmark(chunks, questions)

    results_dir = ROOT / "results"
    results_dir.mkdir(exist_ok=True)
    figures = make_figures(report, results_dir / "figures")
    report["figures"] = figures
    (results_dir / "evaluation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (results_dir / "summary.md").write_text(summary_markdown(report), encoding="utf-8")
    print(f"Wrote results/evaluation.json, results/summary.md, figures: {figures}")


if __name__ == "__main__":
    main()
