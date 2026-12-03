# Advanced RAG Chatbot — Complete Feature Inventory

This document lists every feature, algorithm, guardrail, and engineering capability implemented in the **RagQuest** Advanced Retrieval-Augmented Generation (RAG) Chatbot.

---

## 1. Multi-Format Document Ingestion & Parsing (`ingestion/parsers.py`)

- **PDF Parsing + Vision OCR Fallback (`parse_pdf`):**
  - Extracts text blocks, structural headings, and tables (converted to Markdown tables with `page.find_tables()` while avoiding duplicate text extraction inside table bounding boxes).
  - Automatically detects scanned/image-only PDF pages with empty text layers, renders them at 2× resolution, and extracts text via **Google Gemini Vision OCR** (`_ocr_page_with_gemini`).
- **Word Documents (`parse_docx`):**
  - Groups consecutive paragraphs under their parent section headings (`Heading` styles or numbered headings) to preserve full policy/section context.
  - Extracts embedded DOCX tables intact into Markdown format.
- **Spreadsheets & Tabular Data (`parse_excel`, `parse_csv`):**
  - Parses multi-sheet Excel workbooks (`.xlsx`, `.xls`) with `openpyxl`, preserving `sheet_name` and row ranges in 30-row batches.
  - Parses CSV files (`.csv`) in 25-row Markdown table batches and automatically generates a **CSV Dataset Summary** element (total row count, column names, and value counts for low-cardinality categorical columns).
- **SQLite Databases (`parse_sqlite`):**
  - Supports `.db`, `.sqlite`, and `.sqlite3` files.
  - Extracts each table's `CREATE TABLE` schema, total row count, automatic `GROUP BY` value distributions for categorical columns, `MIN/MAX/AVG/SUM` summaries for numeric columns, and 25-row Markdown table batches.
- **Structured JSON / JSONL (`parse_json`):**
  - Parses JSON arrays, objects, and line-delimited JSONL into readable 10-record batches with record-range metadata.
- **Log Files (`parse_log`):**
  - Parses `.log` files in 60-line windows with `[Line N]` prefixes and `Log Lines X-Y` section headings.
- **Markdown, HTML & Plain Text (`parse_markdown`, `parse_html`, `parse_txt`):**
  - Preserves `#`–`######` headings in Markdown and extracts clean headings, paragraphs, lists, and tables from HTML (stripping `<script>`, `<style>`, `<noscript>`, `<svg>`).
- **Recursive Directory Ingestion (`AdvancedRAGPipeline.ingest_directory`):**
  - Batch-ingests entire nested folders of supported files cleanly.
- **Rich Metadata Attachment (`Chunk`):**
  - Every chunk carries `chunk_id`, `document_id`, `source_filename`, `parent_id`, `page_number` / `sheet_name`, `section_heading`, `subsection_heading`, `source_location`, `element_type`, and `upload_timestamp`.

---

## 2. Structure-Aware Parent-Child Chunking (`ingestion/chunker.py`)

- **Parent-Child (Small-to-Big) Retrieval Strategy:**
  - Embeds small **child chunks** (`350` chars, `50`-char sliding overlap) for high-precision semantic and lexical matching.
  - Resolves and passes larger **parent chunks** (`1200` chars, `150`-char sliding overlap) to the LLM so rules, conditions, and surrounding exceptions stay intact.
- **Table Preservation:**
  - Tables are never split arbitrarily across rows; larger tables are split into child batches that repeat the Markdown column header lines on every child chunk.
- **Document Registry & Clean Lifecycle (`ingestion/manager.py`):**
  - Persistent `documents_registry.json` tracks uploaded documents, chunk counts, and timestamps, supporting clean per-document replacement and deletion across ChromaDB, BM25, and the registry.

---

## 3. Advanced Retrieval Pipeline (`retrieval/`)

- **Dense Semantic Search (`embeddings.py`, `vector_store.py`):**
  - Powered by `gemini-embedding-001` (`3072`-dim) with batch embedding (`search_batch`) and automatic dimension-consistent local fallback on `429 RESOURCE_EXHAUSTED` quota limits.
  - Backed by persistent **ChromaDB** (`hnsw:space: cosine`).
- **Sparse Keyword Search (`bm25_search.py`):**
  - Powered by `BM25Okapi` (`rank_bm25`) with custom tokenization that removes stopwords while preserving comparison/negation qualifiers (`not`, `less`, `more`, `under`, `over`, `within`, `exceed`) and currency/percentage tokens (`$20`, `20%`).
  - Applies **1.25× section-heading boost** and **1.20× numerical/currency match boost** for exact figures, thresholds, and durations.
- **Hybrid Search with Reciprocal Rank Fusion (`hybrid_fusion.py`):**
  - Fuses Dense Vector and Sparse BM25 rankings using **RRF** ($k=60$), deduplicating candidates while preserving both dense and sparse rank metadata.
- **Cross-Encoder Reranking (`reranker.py`):**
  - Uses local ONNX **FlashRank** (`ms-marco-TinyBERT-L-2-v2`) blended with Hybrid RRF (`0.65 * rerank_score + 0.35 * rrf_score`) to maximize precision without discarding strong exact matches.
- **Conversational Query Contextualization & Multi-Query Expansion (`query_transform.py`):**
  - Rewrites follow-up questions containing pronouns or short references into standalone search queries using recent chat history.
  - Optional Multi-Query Expansion and HyDE (Hypothetical Document Embeddings) support.
- **Multi-Part Query Decomposition (`decomposer.py`):**
  - Detects complex multi-part/multi-hop questions (`is_complex_query`) and decomposes them into up to 12 atomic subqueries so each requirement undergoes independent retrieval.
- **Bounded Iterative Retrieval Repair (`rag_pipeline.py`):**
  - Assesses evidence sufficiency per subquery (checking rerank score, lexical overlap, and numerical/duration presence).
  - Automatically triggers up to `MAX_REPAIR_ATTEMPTS = 2` reformulated/expanded hybrid searches for weak or unanswered subqueries.
- **Subquestion Coverage Tracking & Diversity-Aware Context Allocation:**
  - Tracks `YES` / `PARTIAL` / `NO` evidence status per subquestion and allocates context slots round-robin across all subqueries so one dominant topic cannot starve other parts of a complex question.

---

## 4. Grounded Generation & Anti-Hallucination Guardrails (`generation/`)

- **Strict Grounding System Prompt (`prompts.py`):**
  - Enforces zero-hallucination answering exclusively from retrieved `[CONTEXT]` blocks at deterministic temperature (`0.1`), preserving exact numerical thresholds and qualifiers.
- **Claim-Specific Inline Citations (`guardrails.py`):**
  - Enforces inline citations (`[filename, p. X, Section: Y]` / `[filename, Sheet: Z]`) and validates cited filenames against actually retrieved sources.
- **Nuanced Abstention Logic:**
  - Distinguishes `EXPLICITLY_STATED`, `PARTIALLY_STATED`, and `NOT_FOUND_AFTER_RETRIEVAL`—refusing unsupported queries with `"I cannot find the answer to this in the provided documents."` and explicitly labeling missing sub-parts on multi-part questions.
- **Resilient Streaming LLM Client (`llm.py`):**
  - Uses Google Gemini (`gemini-3.5-flash-lite` default, configurable via `.env`) with NDJSON token streaming, exponential-backoff retries, and automatic fallback model promotion on `429`/`503` API errors.

---

## 5. Evaluation, Debugging & API (`evaluation/`, `api/`, `tests/`)

- **Retrieval & Generation Metrics (`evaluation/metrics.py`):**
  - Computes `Recall@K`, `Precision@K`, `MRR`, `NDCG@K`, `Subquestion Evidence Coverage`, `Citation Precision`, `Context Utilization`, `Abstention Accuracy`, and failure root-cause attribution (`analyze_failure`).
- **Retrieval Debugging Mode:**
  - `POST /api/debug/retrieve` and `"debug": true` on `/api/chat` / `/api/chat/stream` expose decomposed subqueries, repair attempts, per-chunk dense/BM25/RRF/rerank scores, coverage state, and stage-by-stage latencies.
- **Automated Test Suites (`tests/`):**
  - End-to-end multi-format suite (`test_end_to_end.py`), per-query latency benchmark (`bench_latency.py`), and 11-case Before/After HR Policy regression benchmark (`test_retrieval_regression.py` + `hr_benchmark_dataset.json`).
- **FastAPI Backend (`api/main.py`):**
  - Exposes `/api/upload`, `/api/documents`, `/api/documents/{filename}`, `/api/chat`, `/api/chat/stream`, `/api/debug/retrieve`, `/api/clear`, and `/api/health`.

---

## 6. Light-Mode Web UI (`frontend/`)

- **Clean Distraction-Free Light Theme (`index.html`, `style.css`, `app.js`):**
  - Drag-and-drop multi-file uploader with real-time ingestion status.
  - Indexed document list with file-type badges, chunk counts, and per-document delete buttons.
  - Pipeline toggles for **Hybrid Search**, **Cross-Encoder Reranking**, **Multi-Query Expansion**, **Top-K slider**, **Clear Chat**, and **Reset KB**.
  - Streaming Markdown responses with rendered **inline citation pills** and an expandable **Sources & Retrieved Context** accordion displaying exact chunks, page/sheet locations, and reranker scores.
