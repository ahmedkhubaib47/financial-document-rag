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

## Status

In development. Components, evaluation results and reproduction instructions will be added as they are implemented and tested. No performance claims are made until measured.

## Limitations

- Demonstration scale: public/synthetic corpus, not production document volumes.
- Evaluation results will depend on the chosen embedding and generation models, which will be documented with the results.
