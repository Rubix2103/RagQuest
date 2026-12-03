# Production-Grade Advanced RAG Chatbot

A modular, enterprise-ready Retrieval-Augmented Generation (RAG) chatbot engineered for **maximum accuracy** and **zero hallucination**. Supports multi-format document ingestion, Parent-Child (Small-to-Big) chunking, Hybrid Search (Dense Vector + Sparse BM25 via Reciprocal Rank Fusion), Cross-Encoder Reranking (FlashRank), Conversational Query Contextualization, and strict inline citation grounding.

---

## Architecture & Directory Structure

```text
RagQuest/
├── ingestion/          # Multi-format parsers (PDF, DOCX, XLSX, CSV, MD, HTML, TXT) + Parent-Child chunker
├── retrieval/          # Gemini embeddings, ChromaDB vector store, BM25 sparse search, RRF fusion, FlashRank reranker
├── generation/         # Gemini 3.8 Flash streaming client, strict grounding prompts, anti-hallucination guardrails
├── evaluation/         # Grounding, faithfulness, and citation precision metrics
├── api/                # FastAPI REST & NDJSON streaming server
├── frontend/           # Clean, light-themed distraction-free UI
├── tests/              # End-to-end verification tests
├── RAG_Architecture_and_Design_Report.pdf  # Comprehensive technical architectural report
├── run.py              # Application entry point
└── .env.example        # Environment configuration template
```

## Setup & Installation

1. **Create and activate a virtual environment (Python 3.11+ recommended):**
   ```bash
   python -m venv .venv
   # Windows:
   .\.venv\Scripts\activate
   # Linux/macOS:
   source .venv/bin/activate
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Configure Environment Variables:**
   Copy `.env.example` to `.env` and set your `GEMINI_API_KEY`:
   ```bash
   cp .env.example .env
   ```

## Running the Application

Start the FastAPI backend and web UI:
```bash
python run.py
```
Open your browser and navigate to: **http://127.0.0.1:8000**

## Key Capabilities

- **Multi-Format Ingestion:** PDF (tables & layout), DOCX, Excel (`.xlsx`), CSV, Markdown, HTML, and TXT.
- **Parent-Child Retrieval:** Indexes small child chunks (350 chars) for precise semantic matching, while passing full parent windows (1200 chars) to the LLM. Tables are kept intact.
- **Hybrid Search + RRF:** Combines Dense Vector embeddings (`gemini-embedding-001`) with Sparse BM25 (`rank-bm25`) using Reciprocal Rank Fusion ($k=60$).
- **Cross-Encoder Reranking:** Reranks top-20 fused candidates using FlashRank (`ms-marco-TinyBERT-L-2-v2`).
- **Strict Anti-Hallucination Guardrails:** Pre-generation relevance grading, strict grounding system prompts, inline citation enforcement (`[filename, p. X]`), and explicit refusal when facts are absent.
