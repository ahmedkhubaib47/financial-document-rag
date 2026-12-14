# Financial Document RAG

An independent public demonstration of a retrieval-augmented generation (RAG) system for financial documents, built with public or synthetic documents.

> **Disclosure:** This is an independent demonstration of relevant technical skills, developed for portfolio purposes. It is not Truist's system and contains no Truist source code, proprietary architecture, internal data or research materials. It reflects skills from graduate research experience involving a Truist-related project at Georgia State University.

## Problem

Financial document question-answering is only useful if answers are grounded in source text and verifiable. This system is designed around grounded citations and measured retrieval and hallucination performance, not just fluent generation.

## Components

- Document ingestion and PDF parsing
- Text chunking and embeddings
- Vector search
- Retrieval evaluation
- LLM response generation with grounded citations
- Hallucination evaluation
- Sensitive-information protection
- FastAPI backend
- Docker deployment

## Architecture

- `src/finrag/documents.py` — document loading (text/Markdown; PDF via optional `pypdf`)
- `src/finrag/redaction.py` — sensitive-information redaction at ingestion and on answers
- `src/finrag/chunking.py` — sentence-aware chunking with overlap
- `src/finrag/index.py` — TF-IDF vector index with cosine-similarity search
- `src/finrag/generation.py` — grounded extractive answer generation with inline citations; pluggable LLM backend interface
- `src/finrag/grounding.py` — groundedness verification of cited claims against retrieved sources
- `src/finrag/evaluation.py` — recall@k and MRR on a labeled query set
- `app/main.py` — FastAPI service (`/health`, `/ingest`, `/query`)
- `data/sample/` — synthetic financial corpus (fictional institutions)
- `data/eval/queries.json` — labeled evaluation queries

## Evaluation Results

Measured on the bundled synthetic corpus (6 documents, 13 chunks) with 13 labeled queries; reproduce with `python scripts/run_evaluation.py` (full output in `results/evaluation.json`):

| Metric | Value |
|---|---|
| Recall@1 | 0.962 |
| Recall@3 | 1.000 |
| Recall@5 | 1.000 |
| Mean reciprocal rank | 1.000 |
| Mean answer groundedness | 1.000 |
| Abstentions | 0 / 13 |

Three synthetic identifiers embedded in the corpus (email, payment card, account number) were redacted at ingestion and never entered the index. These figures describe a small synthetic corpus and are not evidence of production retrieval quality.

## Running Locally

```bash
pip install -r requirements.txt
python scripts/run_evaluation.py
uvicorn app.main:app --reload   # then POST /query {"question": "..."}
docker build -t financial-document-rag . && docker run -p 8000:8000 financial-document-rag
```

No external API keys are required: generation is extractive by default, and a hosted LLM can be substituted through the `AnswerBackend` interface in `src/finrag/generation.py`, paired with the groundedness checker.

## Status

Implemented and tested: ingestion, redaction, chunking, TF-IDF retrieval, grounded cited answers with abstention, groundedness verification, retrieval evaluation, FastAPI backend, and Docker deployment. The corpus and all institutions in it are synthetic.

## Limitations

- Demonstration scale: public/synthetic corpus, not production document volumes.
- TF-IDF retrieval is lexical; dense embeddings would improve semantic recall and can replace `TfidfIndex` behind the same interface.
- Extractive generation guarantees citation support but cannot synthesize across passages the way an LLM backend could; the groundedness checker exists to police that trade-off.
