# RagQuest — Comprehensive Generalization Evaluation Report

## 1. Dataset Report & Document-Level Splits

A diverse **22-document** multi-domain benchmark was collected across **9 domains** and **10 file formats** (`PDF`, `Scanned PDF`, `DOCX`, `XLSX`, `CSV`, `JSON`, `JSONL`, `HTML`, `MD`, `TXT`, `SQLite .db`), mixing **10 real-world authoritative documents** and **12 controlled multi-format fixtures**, split deterministically at the **document level** (`seed=42`, 60% / 20% / 20%):

- **Dev Split (13 docs, 75 validated questions):** `arxiv_1706_03762_attention.html`, `who_hand_hygiene_fact_sheet.html`, `rfc8259_json_spec.txt`, `us_constitution_bill_of_rights.txt`, `university_academic_regulations_2026.pdf`, `veridian_fy2025_financials.xlsx`, `apex_cloud_msa_2026.pdf`, `thermosense_pro_manual.jsonl`, `medcare_clinic_tariffs.db`, `warehouse_sla_metrics.csv`, `scanned_safety_bulletin.pdf`, `api_rate_limits.json`, `regional_sales_q3_2026.csv`.
- **Validation Split (4 docs, 18 validated questions):** `python_pep8_style_guide.html`, `nist_csf_overview.html`, `aurora_health_shield_policy.docx`, `datastream_v5_release_notes.md`.
- **Final Held-Out Split (5 docs, 20 validated questions — untouched during development/tuning):** `rfc9110_http_semantics_excerpt.txt`, `apache_2_0_license.txt`, `arxiv_2005_11401_rag.pdf`, `gnu_gpl_v3.md`, `global_travel_expense_policy.docx`.

Full provenance (source URLs, licenses, domains, formats, sizes, and split assignments) is recorded in [generalization_manifest.json](file:///c:/Users/test/Desktop/RagQuest/evaluation/generalization_manifest.json).

---

## 2. Retrieval Ablation Results (Dev Split, 75 Questions)

| Experiment | Dense | BM25 | Hybrid RRF | Reranker | Recall@1 | Recall@5 | Recall@10 | MRR | NDCG@5 | Subq Coverage |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **A_dense_only** | ON | OFF | OFF | OFF | 0.830 | 0.942 | 0.942 | 0.888 | 0.898 | 0.653 |
| **B_bm25_only** | OFF | ON | OFF | OFF | 0.689 | 0.885 | 0.904 | 0.793 | 0.814 | 0.800 |
| **C_hybrid_no_rerank** | ON | ON | ON | OFF | 0.763 | 0.942 | 0.981 | 0.858 | 0.875 | 0.780 |
| **D_hybrid_reranked (initial)** | ON | ON | ON | ON | 0.724 | 0.962 | 0.981 | 0.841 | 0.868 | 0.807 |

---

## 3. Root-Cause Failure Analysis & Evidence-Based Improvements

Inspecting failures on `dev` (`75` questions) and `val` (`18` questions) exposed three concrete generalization bottlenecks:

1. **HTML Heading Isolation (`ingestion/parsers.py`):** `parse_html()` emitted `<h1>`–`<h6>` tags as standalone 1-line `header` elements, detaching paper/section titles from their body text (`sci_attention_paper_q2`). **Fix:** Grouped consecutive headings + paragraphs into cohesive section elements.
2. **Snake-Case Identifier Tokenization (`retrieval/bm25_search.py`):** Tabular/JSON identifiers like `avg_pack_minutes` were indexed as single tokens, failing semantic/lexical matching against `"average time spent on packing items"` (`biz_warehouse_csv_q2`). **Fix:** Split `snake_case` and hyphenated tokens into sub-tokens alongside the full identifier.
3. **TinyBERT Domain Bias on Unfamiliar Corpora (`retrieval/reranker.py`):** Giving `ms-marco-TinyBERT-L-2-v2` a `0.65` weight caused it to over-rank keyword-heavy `"Latest Updates"` blocks (`0.997`) above the actual overview chunk in `nist_csf_overview.html`, lowering `val` `Recall@5` from `0.923` to `0.846`. **Fix:** Re-balanced the blend to `0.35 * rerank_score + 0.65 * rrf_score`.
4. **LLM HTTP Hang Protection (`generation/llm.py`):** Added `http_options=types.HttpOptions(timeout=25000)` to prevent `503`/`DEADLINE_EXCEEDED` stalls.
5. **Local ONNX Embedding Support & HyDE Wiring (`retrieval/embeddings.py`, `api/rag_pipeline.py`):** Added `local-minilm` (`ONNXMiniLM_L6_V2`, 384-dim) and wired `use_hyde` / `use_dense` flags.

---

## 4. Before-and-After Results (Validation Split, 18 Questions, Full E2E)

| Metric | Val Baseline (`A_dense_only`) | Val Initial (`D_hybrid_reranked`) | Val Improved (`D_hybrid_reranked`) | Change vs Initial D |
|---|---:|---:|---:|---:|
| **Recall@5** | 0.923 | 0.846 | **1.000** | +0.154 |
| **Recall@10** | 1.000 | 1.000 | **1.000** | 0.000 |
| **MRR** | 0.857 | 0.778 | **0.853** | +0.075 |
| **NDCG@5** | 0.857 | 0.779 | **0.889** | +0.110 |
| **Subq Coverage** | 0.833 | 0.944 | **0.944** | 0.000 |
| **Answer Completeness** | 0.852 | 0.713 | **0.841** | +0.128 |
| **Citation Precision** | 1.000 | 0.833 | **0.944** | +0.111 |
| **Abstention Accuracy** | 1.000 | 0.600 | **1.000** | +0.400 |
| **Hallucination Rate** | 0.000 | 0.111 | **0.000** | -0.111 |
| **Avg Latency (s)** | 1.389 | 3.568 | **3.482** | -0.086s |

---

## 5. Frozen Final Held-Out Evaluation (5 Untouched Docs, 20 Questions)

Executed **once** after freezing the configuration (`D_hybrid_reranked`, `local-minilm`, `gemini-3.5-flash-lite` + fallback):

- **Recall@1:** `0.643` | **Recall@3:** `0.929` | **Recall@5:** `0.929` | **Recall@10:** `1.000`
- **MRR:** `0.762` | **NDCG@5:** `0.800` | **NDCG@10:** `0.826`
- **Subquestion Coverage:** `0.875`
- **Answer Completeness:** `0.853`
- **Citation Precision:** `1.000`
- **Abstention Accuracy:** `1.000`
- **Hallucination Rate:** `0.000`
- **Avg Latency:** `4.912s`

---

## 6. Reproducibility Commands

```powershell
# 1. Collect / verify multi-domain dataset splits (seed=42)
.\.venv\Scripts\python.exe -m evaluation.collect_datasets

# 2. Run any split or arbitrary unseen directory with isolated indexes
.\.venv\Scripts\python.exe -m evaluation.run_generalization --split dev --config all_ablations --embedding-model local-minilm --run-benchmark --retrieval-only
.\.venv\Scripts\python.exe -m evaluation.run_generalization --split val --config D_hybrid_reranked --embedding-model local-minilm --run-benchmark
.\.venv\Scripts\python.exe -m evaluation.run_generalization --split held_out --config D_hybrid_reranked --embedding-model local-minilm --run-benchmark

# 3. Evaluate a brand-new unseen folder from judges
.\.venv\Scripts\python.exe -m evaluation.run_generalization --dataset-dir ./path/to/new_dataset --config D_hybrid_reranked --embedding-model local-minilm --generate-questions --run-benchmark
```
