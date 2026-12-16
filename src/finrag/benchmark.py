"""Latency and throughput benchmarks for indexing and querying.

Timings use ``time.perf_counter`` over repeated runs on the local
machine; they are comparative (retriever vs retriever, corpus size vs
corpus size), not absolute performance claims. Because the development
machine is shared, per-query latency is the minimum over repeats (and
index time the minimum over fits), which is far less sensitive to
scheduling contention than a mean; percentiles are taken over those
per-query minima. A replicated-corpus
scaling mode duplicates chunks with distinct ids to show how query
latency grows with index size — replicated text is labeled as such
wherever the numbers are reported.
"""

from __future__ import annotations

import statistics
import time
from dataclasses import dataclass

from .chunking import Chunk
from .retrievers import make_retriever


@dataclass(frozen=True)
class BenchmarkResult:
    retriever: str
    n_chunks: int
    index_seconds: float
    query_mean_ms: float
    query_p50_ms: float
    query_p95_ms: float
    queries_per_second: float


def replicate_chunks(chunks: list[Chunk], target: int) -> list[Chunk]:
    """Tile ``chunks`` (with suffixed ids) until at least ``target`` exist."""
    if not chunks:
        raise ValueError("Cannot replicate an empty chunk list")
    replicated: list[Chunk] = []
    replica = 0
    while len(replicated) < target:
        for chunk in chunks:
            replicated.append(
                Chunk(
                    chunk_id=f"{chunk.chunk_id}#r{replica}",
                    doc_id=chunk.doc_id,
                    title=chunk.title,
                    text=chunk.text,
                    position=len(replicated),
                    section=chunk.section,
                )
            )
            if len(replicated) >= target:
                break
        replica += 1
    return replicated


def benchmark_retriever(
    name: str,
    chunks: list[Chunk],
    queries: list[str],
    repeats: int = 3,
    top_k: int = 5,
) -> BenchmarkResult:
    """Time index construction and per-query latency for one retriever."""
    if not queries:
        raise ValueError("At least one benchmark query is required")
    index_times: list[float] = []
    index = None
    for _ in range(repeats):
        index = make_retriever(name)
        start = time.perf_counter()
        index.fit(chunks)
        index_times.append(time.perf_counter() - start)
    assert index is not None
    # Warm-up pass so first-call overhead does not skew percentiles.
    for query in queries:
        index.search(query, top_k=top_k)
    best_ms = [float("inf")] * len(queries)
    for _ in range(repeats):
        for i, query in enumerate(queries):
            start = time.perf_counter()
            index.search(query, top_k=top_k)
            best_ms[i] = min(best_ms[i], (time.perf_counter() - start) * 1000.0)
    latencies_ms = sorted(best_ms)
    mean_ms = statistics.fmean(latencies_ms)
    return BenchmarkResult(
        retriever=name,
        n_chunks=len(chunks),
        index_seconds=min(index_times),
        query_mean_ms=mean_ms,
        query_p50_ms=latencies_ms[len(latencies_ms) // 2],
        query_p95_ms=latencies_ms[min(len(latencies_ms) - 1, int(0.95 * len(latencies_ms)))],
        queries_per_second=1000.0 / mean_ms if mean_ms else float("inf"),
    )
