---
title: Trustworthy RAG Evaluation Dashboard
emoji: 🔍
colorFrom: indigo
colorTo: purple
sdk: gradio
sdk_version: "4.44.0"
app_file: app.py
pinned: false
license: mit
short_description: RAG pipeline with live hallucination scoring and evaluation
---

# Trustworthy RAG Evaluation Dashboard

An end-to-end **Retrieval-Augmented Generation (RAG)** system with real-time trustworthiness evaluation.

## Features

- **PDF Upload & Auto-Indexing** — upload any research paper; the system chunks, embeds, and indexes it
- **Semantic Retrieval** — ChromaDB with cosine similarity (all-MiniLM-L6-v2 embeddings)
- **Grounded Generation** — Groq Llama-3.1-8b-instant with chunk citations [1], [2], ...
- **Live Hallucination Scoring**:
  - Faithfulness (LLM-as-a-judge)
  - Answer Relevancy (LLM-as-a-judge)
  - Context Coverage (heuristic)
  - Specificity (heuristic)
  - Latency breakdown
  - Avg retrieval score
- **4-tier Safety Label** — LOW / MEDIUM / HIGH risk + SAFE REFUSAL
- **Experiment Comparison Log** — auto-logs every query for side-by-side comparison
- **Downloadable Evaluation Report** — CSV export of all experiments

## Setup

### Required Secret

Set `GROQ_API_KEY` in your Space's **Settings → Variables and Secrets**.  
Get a free key at [console.groq.com](https://console.groq.com).

### Local Run

```bash
pip install -r requirements.txt
export GROQ_API_KEY=your_key_here
python app.py
```

## Stack

| Component | Technology |
|---|---|
| Embeddings | sentence-transformers/all-MiniLM-L6-v2 |
| Vector DB | ChromaDB (cosine similarity) |
| LLM | Groq llama-3.1-8b-instant |
| Framework | LangChain + Gradio |
| Evaluation | LLM-as-a-judge (RAGAS proxy) |

## Academic Context

Built as part of a final project evaluating trustworthy AI in RAG systems.  
Evaluation metrics (Precision@3, Recall@3, MRR, Faithfulness, Relevancy) are all computed from real pipeline runs — no simulated values.
