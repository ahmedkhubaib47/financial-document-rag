# Financial Document RAG

Ahmed Khubaib — MS in Quantitative Risk Analysis and Management, Georgia State University (expected May 2027); BSc (Hons) Management Science, LUMS

## Abstract

A retrieval-augmented generation (RAG) system for financial documents with
grounded citations, measured retrieval quality, and calibrated abstention —
evaluated on a synthetic corpus and on real public SEC EDGAR 10-K excerpts.

> **Note:** This is my own work, developed independently. The synthetic corpus
> describes fictional institutions; the EDGAR corpus is public SEC filings
> (see provenance below). No proprietary code or data is included.

## Research question and contribution

For financial-document question answering, which design choices
actually drive measured quality: the chunking strategy, the lexical
retriever, or the abstention threshold? The contribution is a
controlled comparison — three chunking strategies crossed with three
retrievers (TF-IDF, BM25, hybrid reciprocal-rank fusion) on two
labeled corpora with unanswerable questions included — that separates
retrieval quality (section-level Recall@k, MRR, nDCG) from abstention
behavior (coverage/accuracy/unanswerable-declined sweeps), and shows
where a fused rank score cannot serve as a confidence signal. Answers
are extractive and cited, so groundedness is guaranteed by design and
the retrieval and abstention layers can be measured without a
generative model's variance confounding the comparison.

## Problem

Financial-document question answering must retrieve the correct
passage, cite it, and decline questions the corpus cannot answer.
This project implements that pipeline with lexical retrievers and
extractive, cited answers, and measures retrieval quality and
abstention behavior on a synthetic corpus and on public SEC filings.

## What this project demonstrates

- **Three retrievers behind one interface** — TF-IDF cosine, Okapi BM25
  (implemented from scratch in pure Python/NumPy), and hybrid reciprocal-rank
  fusion (RRF) of the two.
- **Three chunking strategies compared empirically** — fixed-size windows,
  sentence packing, and section-aware chunking that never crosses a section
  boundary.
- **A real public corpus** — Item 1A (Risk Factors) and Item 7 (MD&A) excerpts
  from four insurers' FY2025 Form 10-K filings, downloaded from SEC EDGAR with
  a reproducible downloader and a provenance manifest.
- **Labeled evaluation with unanswerable questions** — 36 + 24 answerable
  queries with known relevant document *and section*, plus 8 + 6
  out-of-corpus questions used to measure abstention.
- **Abstention threshold analysis** — coverage vs. accuracy sweeps showing how
  the confidence threshold trades answered questions against correctly
  declining unanswerable ones, and why rank-fusion scores break that signal.
- **Grounded generation** — extractive answers composed only of cited source
  sentences, with a groundedness verifier and sensitive-information redaction
  (SSN, email, Luhn-validated payment cards, account numbers, phone) applied
  at ingestion and again on answers.
- **Latency/throughput benchmarks**, a **CLI**, a **FastAPI service**, and
  **Docker** deployment. No external API keys are required.

## Architecture

```
documents ─▶ redaction ─▶ chunking ─▶ index ─▶ retrieval ─▶ extractive answer
 (md/txt/pdf)  (ingest)   fixed/      tfidf/     top-k        + citations
                           sentence/   bm25/                   │
                           section     hybrid                  ▼
                                                    groundedness verification
                                                    + abstention threshold
```

| Module | Responsibility |
|---|---|
| `src/finrag/documents.py` | Document loading (text/Markdown; PDF via optional `pypdf`) |
| `src/finrag/redaction.py` | Sensitive-identifier redaction (Luhn check for cards) |
| `src/finrag/chunking.py` | Fixed / sentence / section-aware chunking; section attribution |
| `src/finrag/index.py` | TF-IDF cosine index |
| `src/finrag/retrievers.py` | BM25 inverted index, hybrid RRF fusion, retriever factory |
| `src/finrag/generation.py` | Grounded extractive answers; pluggable `AnswerBackend` for an LLM |
| `src/finrag/grounding.py` | Verifies cited claims against retrieved sources |
| `src/finrag/evaluation.py` | Recall/Precision/HitRate/nDCG@k, MRR, abstention sweeps |
| `src/finrag/edgar.py` | SEC EDGAR downloader + Item 1A/7 section extractor |
| `src/finrag/benchmark.py` | Index/query latency and throughput benchmarks |
| `src/finrag/pipeline.py` | End-to-end ingest → answer pipeline (configurable retriever/chunking) |
| `src/finrag/cli.py` | `python -m finrag query / evaluate / download-edgar` |
| `app/main.py` | FastAPI service (`/health`, `/ingest`, `/query`) |

## Repository structure

```
src/finrag/   documents, redaction, chunking, index, retrievers,
              generation, grounding, evaluation, EDGAR download,
              benchmark, pipeline, CLI
app/          FastAPI service
data/sample/  synthetic corpus (fictional institutions)
data/edgar/   public SEC filing excerpts and provenance manifest
data/eval/    labeled evaluation queries
scripts/      run_evaluation.py, download_edgar.py
results/      evaluation JSON, summary tables, figures
tests/        38 tests
```

## Corpora and provenance

### Synthetic corpus (`data/sample/`, synthetic)

Six short documents about two fictional institutions (Meridian Bancorp,
Northgate Insurance Group), 10,138 characters, with three planted synthetic
identifiers (email, payment card, account number) that must be redacted at
ingestion. Labeled queries: `data/eval/queries.json` (36 answerable,
8 unanswerable).

### SEC EDGAR corpus (`data/edgar/`, public filings)

Item 1A and Item 7 prose excerpts (first 20,000 characters of prose per
section; tables/numeric schedules omitted by the extractor) from the most
recent Form 10-K of four insurance companies, downloaded from SEC EDGAR.
Total committed excerpt text is ~160 KB; raw filing HTML (7–14 MB each) is
cached under `data/edgar/cache/` and gitignored. Full provenance — accession
numbers, filing dates, source URLs, SHA-256 — is in `data/edgar/manifest.json`.

| Company | Ticker | Accession | Filed | Period ended | Excerpt |
|---|---|---|---|---|---:|
| The Travelers Companies, Inc. | TRV | 0000086312-26-000065 | 2026-02-12 | 2025-12-31 | 39,929 chars |
| Aflac Incorporated | AFL | 0001628280-26-011402 | 2026-02-25 | 2025-12-31 | 40,423 chars |
| MetLife, Inc. | MET | 0001099219-26-000013 | 2026-02-19 | 2025-12-31 | 39,751 chars |
| The Allstate Corporation | ALL | 0000899051-26-000031 | 2026-02-20 | 2025-12-31 | 39,382 chars |

**Access and reuse.** SEC filings are public documents retrieved from
SEC EDGAR under the SEC's fair-access policy (descriptive User-Agent,
spaced requests; no account or API key). Only short excerpts are
committed, with accession numbers, filing dates, source URLs, and
SHA-256 hashes in `data/edgar/manifest.json` so any excerpt can be
traced to its filing; raw filing HTML is cached locally and
git-ignored. The synthetic corpus and both labeled query sets were
written for this project and describe fictional institutions.

Labeled queries: `data/eval/queries_edgar.json` (24 answerable — six per
company across Risk Factors and MD&A — and 6 unanswerable). Questions were
written against topics verified present in the downloaded excerpts.
Re-download or extend with `python scripts/download_edgar.py`
(SEC fair-access: descriptive User-Agent, spaced requests). Note that some
large banks' 10-Ks incorporate MD&A by reference to later pages rather than
under the Item 7 heading, so the extractor targets filers with conventional
Item 7 sections; it raises rather than guessing when a section is not found.

## Methods

- **Relevance levels.** A retrieved chunk is a hit at *document* level when its
  document is labeled relevant, and at *section* level when its section also
  matches. Duplicate chunks from one unit count once. Section level is the
  informative metric here: document-level Recall@5 saturates at 1.000 on both
  corpora (EDGAR questions name the company, as real users do).
- **Chunk section attribution.** Section-aware chunks belong to their section
  by construction; fixed/sentence chunks are attributed to the section
  contributing most of their characters.
- **Abstention.** The extractive backend abstains when no passage scores at or
  above a confidence threshold (or no retrieved sentence overlaps the question
  enough). Groundedness of extractive answers is 1.0 by construction, so
  retrieval confidence is the operative signal. Sweeps replay the full
  retrieve-then-answer step at thresholds set from top-1 score quantiles, so
  each retriever is swept on its own score scale. *Coverage* = answerable
  questions answered; *accuracy* = answered questions whose cited passages
  include the labeled document/section; *unanswerable declined* = share of
  out-of-corpus questions correctly refused.
- **Latency.** Min-of-repeats per query on a shared development machine;
  comparative, order-of-magnitude only. Scaling runs replicate EDGAR chunks
  with distinct ids (latency growth only, not quality).

## Results

All numbers below are measured outputs of `python scripts/run_evaluation.py`;
full grid in [`results/evaluation.json`](results/evaluation.json), generated
tables in [`results/summary.md`](results/summary.md), figures in
[`results/figures/`](results/figures/).

### Retrieval quality (section level)

Synthetic corpus — 36 answerable queries:

| Chunking | Chunks | Retriever | Recall@1 | Recall@5 | Recall@10 | MRR | nDCG@5 |
|---|---:|---|---:|---:|---:|---:|---:|
| fixed | 13 | tfidf / bm25 / hybrid | 0.750 | 0.806 | 0.806 | 0.778 | 0.785 |
| sentence | 13 | tfidf / bm25 / hybrid | 0.778 | 0.806 | 0.806 | 0.792 | 0.795 |
| section | 24 | tfidf / bm25 / hybrid | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |

SEC EDGAR corpus — 24 answerable queries:

| Chunking | Chunks | Retriever | Recall@1 | Recall@5 | Recall@10 | MRR | nDCG@5 |
|---|---:|---|---:|---:|---:|---:|---:|
| fixed | 212 | tfidf | 0.875 | 1.000 | 1.000 | 0.925 | 0.944 |
| fixed | 212 | bm25 | 0.833 | 1.000 | 1.000 | 0.906 | 0.930 |
| fixed | 212 | hybrid | 0.833 | 1.000 | 1.000 | 0.906 | 0.930 |
| sentence | 248 | tfidf | 0.875 | 1.000 | 1.000 | 0.925 | 0.944 |
| sentence | 248 | bm25 | 0.792 | 1.000 | 1.000 | 0.885 | 0.915 |
| sentence | 248 | hybrid | 0.833 | 1.000 | 1.000 | 0.906 | 0.930 |
| section | 264 | tfidf / bm25 / hybrid | 0.833 | 1.000 | 1.000 | 0.904 | 0.928 |

Interpretation:

- **Chunking matters most where sections are short.** On the synthetic corpus,
  fixed/sentence chunks span section boundaries (only 13 chunks for 18
  sections), capping section-level Recall@5 at 0.806; section-aware chunking
  reaches 1.000 — helped by short, vocabulary-distinct synthetic sections and
  the heading prefix, so treat the perfect score as a small-corpus artifact,
  not a general claim. On EDGAR, where sections are long, all strategies reach
  Recall@5 = 1.000 and differ only in MRR (fixed/sentence TF-IDF best, 0.925).
- **Retrievers are close on these corpora.** TF-IDF has slightly higher EDGAR MRR than BM25;
  hybrid RRF lands between its components rather than above both, which is
  expected when the two rankings largely agree. The synthetic corpus is too
  small to separate them at all (identical metrics).
- **End-to-end** (default TF-IDF + sentence): mean groundedness 1.000 on both
  corpora; citation accuracy among answered 1.000; but at the default 0.05
  threshold only 1/8 (synthetic) and 1/6 (EDGAR) unanswerable questions are
  declined — the threshold, not retrieval, is the limiting factor, which motivates
  the sweep below. The three planted synthetic identifiers were redacted at
  ingestion; EDGAR ingestion required no redactions (accession numbers and
  year sequences correctly survive the Luhn-checked card pattern).

![Retrieval comparison](results/figures/retrieval_comparison.svg)
![Chunking comparison](results/figures/chunking_comparison.svg)

### Abstention threshold analysis (sentence chunking)

Selected sweep points (full sweep in `results/summary.md`):

| Corpus | Retriever | Threshold | Coverage | Accuracy | Unanswerable declined |
|---|---|---:|---:|---:|---:|
| synthetic | tfidf | 0.000 | 1.000 | 0.806 | 0.125 |
| synthetic | tfidf | 0.205 | 0.861 | 0.839 | 0.750 |
| synthetic | tfidf | 0.236 | 0.750 | 0.815 | 1.000 |
| synthetic | bm25 | 8.756 | 0.750 | 0.889 | 1.000 |
| synthetic | hybrid | 1.000 | 1.000 | 0.806 | 0.250 |
| edgar | tfidf | 0.000 | 1.000 | 0.958 | 0.167 |
| edgar | tfidf | 0.122 | 0.917 | 0.955 | 0.833 |
| edgar | tfidf | 0.227 | 0.375 | 1.000 | 1.000 |
| edgar | bm25 | 15.903 | 0.750 | 0.944 | 1.000 |
| edgar | hybrid | 1.000 | 0.708 | 1.000 | 0.833 |

- A moderate TF-IDF threshold captures most of the abstention benefit at a small coverage cost:
  on EDGAR, 0.122 keeps 91.7% coverage while declining 83.3% of unanswerable
  questions (vs. 16.7% at threshold 0).
- **Hybrid RRF scores are nearly useless as a confidence signal**: fused scores
  cluster at ~1.0 regardless of relevance, so the sweep has almost no usable
  operating points between "answer everything" and "answer nothing". A
  production hybrid system needs a calibrated confidence (e.g. a component
  score or a learned calibrator) for abstention, separate from the fused rank.

![Abstention curves](results/figures/abstention_curves.svg)

### Latency and throughput (sentence chunking, shared development machine)

| Corpus | Retriever | Chunks | Index (s) | Query p50 (ms) | Query p95 (ms) | Queries/s |
|---|---|---:|---:|---:|---:|---:|
| synthetic | tfidf | 13 | 0.026 | 1.16 | 1.63 | 789 |
| synthetic | bm25 | 13 | 0.003 | 0.06 | 0.08 | 17,166 |
| synthetic | hybrid | 13 | 0.027 | 1.50 | 7.69 | 490 |
| edgar | tfidf | 248 | 0.329 | 1.54 | 2.92 | 579 |
| edgar | bm25 | 248 | 0.397 | 0.08 | 0.11 | 12,391 |
| edgar | hybrid | 248 | 0.979 | 8.39 | 17.68 | 124 |

BM25's inverted index is one to two orders of magnitude faster per query than
TF-IDF cosine over the full chunk matrix at this scale; hybrid pays both
costs plus fusion. Replicated-chunk scaling (500 → 5,000 chunks, EDGAR text
duplicated): BM25 median query latency grows 0.12 → 0.96 ms, TF-IDF
13.8 → 89.0 ms, hybrid 2.4 → 22.5 ms (variable shared-machine timings; see
`results/summary.md`).

![Latency scaling](results/figures/latency_scaling.svg)

## Reproducibility

```bash
pip install -r requirements.txt
pip install -r requirements-dev.txt   # tests + figures

# Ask questions (synthetic or EDGAR corpus, any retriever/chunking)
PYTHONPATH=src python -m finrag query "What was the CET1 ratio at year-end?" \
    --corpus data/sample --retriever hybrid --chunking section
PYTHONPATH=src python -m finrag query \
    "How does Travelers describe catastrophe risk from hurricanes and wildfires?" \
    --corpus data/edgar --retriever hybrid --chunking section

# Retrieval metrics for one configuration
PYTHONPATH=src python -m finrag evaluate --corpus data/edgar \
    --queries data/eval/queries_edgar.json --retriever bm25

# Full evaluation grid + abstention sweeps + benchmarks + figures
python scripts/run_evaluation.py

# Refresh / extend the public EDGAR corpus (network access to sec.gov)
python scripts/download_edgar.py --companies TRV AFL MET ALL

# Tests (38 tests, offline; EDGAR parsing tested on fixtures)
python -m pytest tests -q

# API service (FINRAG_RETRIEVER / FINRAG_CHUNKING select the configuration)
uvicorn app.main:app --reload
docker build -t financial-document-rag . && docker run -p 8000:8000 financial-document-rag
```

Environment: Python 3.12 in the committed `Dockerfile` (the code also
runs on Python 3.10 or later); dependencies are pinned as minimum
versions in `requirements.txt`, with tests and figures in
`requirements-dev.txt`. Retrieval, chunking, evaluation, and
abstention sweeps are deterministic given the committed corpora and
query sets — no random seed affects the reported quality metrics.
Latency and throughput figures are timing measurements on a shared
development machine and will differ on other hardware; treat them as
comparative, as noted under Methodology. Re-running
`python scripts/run_evaluation.py` regenerates
`results/evaluation.json`, `results/summary.md`, and the figures from
the committed data, offline; only refreshing the EDGAR corpus
(`scripts/download_edgar.py`) needs network access to sec.gov, and a
refresh can change excerpts if newer filings have appeared.

## Limitations

- **Demonstration scale.** Four filing excerpts (~160 KB) and a 10 KB synthetic
  corpus are not production document volumes; Recall@5 saturates and several
  comparisons (notably retriever choice on the synthetic corpus) cannot be
  separated at this size. Metrics describe these corpora, not production
  retrieval quality.
- **Lexical retrieval only.** TF-IDF/BM25 miss semantic matches; a dense
  encoder can replace any retriever behind the same `fit`/`search` interface.
  Hybrid RRF did not beat its best component here and its scores cannot drive
  abstention without calibration.
- **Extractive generation** guarantees citation support but cannot synthesize
  across passages; an LLM backend can be substituted via `AnswerBackend`,
  paired with the groundedness checker. Groundedness = 1.0 is a property of
  the extractive design, not evidence about LLM hallucination.
- **Excerpt truncation.** EDGAR sections are truncated to 20,000 prose
  characters and tables are dropped, so numeric-schedule questions are out of
  scope; questions were labeled against the excerpts as committed.
- **Hand-labeled queries** (60 answerable total) written by the author against
  known sections; no inter-annotator agreement, and EDGAR questions name the
  company, making document-level retrieval easier than anonymous queries.
- **Latency numbers** come from a shared development machine and are
  comparative only.

## References

- Lewis, P. et al. (2020). Retrieval-augmented generation for
  knowledge-intensive NLP tasks. *Advances in Neural Information
  Processing Systems* 33.
- Robertson, S. and Zaragoza, H. (2009). The probabilistic relevance
  framework: BM25 and beyond. *Foundations and Trends in Information
  Retrieval* 3(4).
- Salton, G. and Buckley, C. (1988). Term-weighting approaches in
  automatic text retrieval. *Information Processing & Management*
  24(5), 513–523.
- Cormack, G. V., Clarke, C. L. A. and Büttcher, S. (2009). Reciprocal
  rank fusion outperforms Condorcet and individual rank learning
  methods. *Proceedings of SIGIR 2009*.
- U.S. Securities and Exchange Commission. EDGAR full-text filing
  archive. https://www.sec.gov/edgar

## Citation

If you use this work, please cite it as below (see also
[`CITATION.cff`](CITATION.cff)):

```bibtex
@software{khubaib_financial_document_rag_2026,
  author  = {Khubaib, Ahmed},
  title   = {Financial Document RAG},
  year    = {2026},
  version = {0.1.0},
  url     = {https://github.com/ahmedkhubaib47/financial-document-rag}
}
```

## Status

Implemented and tested (38 tests): ingestion with redaction, three chunking
strategies, TF-IDF/BM25/hybrid retrieval, grounded cited answers with
abstention, groundedness verification, document- and section-level retrieval
evaluation, abstention sweeps, latency benchmarks, SEC EDGAR corpus
downloader, CLI, FastAPI backend, and Docker deployment.

## License

Code: MIT — see `LICENSE`. The fictional sample documents and evaluation queries in `data/sample/` and `data/eval/` are licensed under CC BY 4.0 — see `LICENSE-DATA`. The SEC EDGAR filings and excerpts in `data/edgar/` are third-party material and are not relicensed here.
