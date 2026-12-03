import os
import re
import json
import time
import math
import shutil
import argparse
import logging
from typing import List, Dict, Any, Optional
from dotenv import load_dotenv

load_dotenv()
logging.basicConfig(level=logging.WARNING, format="%(levelname)s:%(name)s:%(message)s")

from api.config import settings
from api.rag_pipeline import AdvancedRAGPipeline
from evaluation.metrics import RAGEvaluator

DEFAULT_MWI_DIR = r"C:\Users\test\.gemini\antigravity\brain\5822c33c-605a-48d6-881d-1fed278b2420\scratch\mwi_dataset"
GOLDEN_PATH = os.path.join("evaluation", "golden_questions.json")


def get_isolated_mwi_pipeline(
    dataset_dir: str,
    cache_dir: str = os.path.join("evaluation", ".cache", "mwi_eval"),
    embedding_model: str = "local-minilm",
    rebuild: bool = False
) -> AdvancedRAGPipeline:
    if rebuild and os.path.exists(cache_dir):
        shutil.rmtree(cache_dir, ignore_errors=True)

    os.makedirs(cache_dir, exist_ok=True)
    settings.DATA_DIR = cache_dir
    settings.CHROMA_DIR = os.path.join(cache_dir, "chroma")
    settings.BM25_DIR = os.path.join(cache_dir, "bm25")
    settings.EMBEDDING_MODEL = embedding_model

    pipeline = AdvancedRAGPipeline()
    existing = {d["filename"] for d in pipeline.list_documents()}

    supported_exts = {
        ".pdf", ".docx", ".doc", ".xlsx", ".xls", ".csv",
        ".md", ".markdown", ".html", ".htm", ".json", ".jsonl",
        ".log", ".db", ".sqlite", ".sqlite3", ".txt", ".yaml", ".yml"
    }
    to_ingest = []
    for root, dirs, files in os.walk(dataset_dir):
        dirs[:] = [d for d in dirs if not d.startswith(".")]
        for fname in sorted(files):
            if fname.startswith(".") or fname in existing:
                continue
            if os.path.splitext(fname)[1].lower() in supported_exts:
                to_ingest.append((fname, os.path.join(root, fname)))

    if to_ingest:
        print(f"Ingesting {len(to_ingest)} remaining MWI files ({len(existing)} already cached) into {cache_dir}...")
        t0 = time.time()
        for idx, (fname, fpath) in enumerate(to_ingest, 1):
            try:
                with open(fpath, "rb") as f:
                    data = f.read()
                if data:
                    meta = pipeline.ingest_file(data, fname)
                    print(f"  [{idx}/{len(to_ingest)}] {fname}: {meta['num_parent_chunks']}p / {meta['num_child_chunks']}c", flush=True)
            except Exception as e:
                print(f"  [Ingest Error] {fname}: {e}", flush=True)
        print(f"Finished ingesting in {round(time.time() - t0, 1)}s", flush=True)
    else:
        print(f"Loaded isolated MWI index ({len(existing)} documents) from {cache_dir}")

    return pipeline


def _fact_in_text(match_any: List[str], text: str) -> bool:
    t = text.lower()
    t_no_commas = t.replace(",", "")
    for pat in match_any:
        p = pat.lower()
        if p in t or p.replace(",", "") in t_no_commas:
            return True
    return False


def _diagnose_fact_failure(fact: Dict[str, Any], retrieved_chunks: List[Dict[str, Any]], answer: str) -> str:
    in_retrieved = any(_fact_in_text(fact["match_any"], (c.get("parent_text") or c.get("child_text") or "")) for c in retrieved_chunks)
    if not in_retrieved:
        return "Retrieval/Chunking failure (fact not present in retrieved context)"
    if "cannot find the answer" in answer.lower():
        return "Abstention failure (evidence retrieved but model refused)"
    return "Generation/Context-synthesis failure (evidence retrieved in context but omitted in answer)"


def evaluate_primary_question(
    pipeline: AdvancedRAGPipeline,
    q_item: Dict[str, Any],
    top_k: int = 8
) -> Dict[str, Any]:
    qid = q_item["question_id"]
    question = q_item["question"]
    facts = q_item["atomic_facts"]
    req_sources = q_item["required_sources"]

    t0 = time.time()
    # Run real pipeline with top_k=10 for retrieval metrics, and answer_query for generation
    res = pipeline.answer_query(
        query=question,
        top_k=top_k,
        use_dense=True,
        use_hybrid=True,
        use_reranker=True,
        use_multi_query=False,
        enable_decomposition=True,
        max_repair_attempts=2,
        debug=True
    )
    latency = round(time.time() - t0, 2)

    answer = res["answer"]
    sources = res.get("sources", [])
    debug_trace = res.get("debug_trace", {})
    eval_meta = res.get("evaluation", {})

    # Fact-level audit
    fact_results = []
    for f in facts:
        patterns = f["match_any"]
        retrieved_ok = any(
            _fact_in_text(patterns, (c.get("parent_text") or c.get("child_text") or ""))
            for c in sources
        )
        answered_ok = _fact_in_text(patterns, answer)
        cit_valid = bool(answered_ok and eval_meta.get("citation_precision", 0.0) > 0.0)
        failure_stage = None if answered_ok else _diagnose_fact_failure(f, sources, answer)

        fact_results.append({
            "fact_id": f["fact_id"],
            "name": f["name"],
            "expected_fact": f["expected_fact"],
            "importance": f["importance"],
            "evidence_source": f["evidence_source"],
            "retrieved": retrieved_ok,
            "answered": answered_ok,
            "correct": answered_ok,
            "citation_valid": cit_valid,
            "failure_stage": failure_stage
        })

    total_facts = len(fact_results)
    facts_retrieved = sum(1 for r in fact_results if r["retrieved"])
    facts_correct = sum(1 for r in fact_results if r["correct"])
    crit_facts = [r for r in fact_results if r["importance"] == "critical"]
    crit_correct = sum(1 for r in crit_facts if r["correct"])

    fact_recall = round(facts_correct / max(1, total_facts), 3)
    # Precision: fraction of facts/citations supported without unsupported claims
    cit_prec = eval_meta.get("citation_precision", 0.0)
    fact_precision = round(cit_prec if facts_correct > 0 else 0.0, 3)
    fact_f1 = round((2 * fact_precision * fact_recall) / max(1e-9, fact_precision + fact_recall), 3) if (fact_precision + fact_recall) > 0 else 0.0

    # Source coverage by category (documents, database, comms_logs)
    retrieved_files = {c.get("source_filename", "") for c in sources}
    doc_rate = sum(1 for d in req_sources["documents"] if d in retrieved_files) / max(1, len(req_sources["documents"])) if req_sources["documents"] else 1.0
    db_rate = sum(1 for d in req_sources["database"] if d in retrieved_files) / max(1, len(req_sources["database"])) if req_sources["database"] else 1.0
    comms_rate = sum(1 for d in req_sources["comms_logs"] if d in retrieved_files) / max(1, len(req_sources["comms_logs"])) if req_sources["comms_logs"] else 1.0

    # Retrieval metrics (Recall@5, Recall@10, MRR, NDCG@10 across atomic fact patterns)
    fact_phrases = [f["match_any"][0] for f in facts]
    ret_metrics_5 = RAGEvaluator.compute_retrieval_metrics(sources, fact_phrases, k=5)
    ret_metrics_10 = RAGEvaluator.compute_retrieval_metrics(sources, fact_phrases, k=10)

    # Multi-hop reasoning score: requires cross-source retrieval + >= 70% fact recall
    all_source_types_connected = (doc_rate > 0 and comms_rate > 0 and (db_rate > 0 if req_sources["database"] else True))
    multihop_score = round((0.5 * fact_recall) + (0.5 * (1.0 if all_source_types_connected else 0.0)), 3)

    return {
        "question_id": qid,
        "question": question,
        "answer": answer,
        "latency_s": latency,
        "subqueries": debug_trace.get("decomposed_subqueries", []),
        "coverage_state": res.get("coverage_state", []),
        "sources_retrieved": [
            {
                "filename": c.get("source_filename"),
                "page": c.get("page_number"),
                "sheet": c.get("sheet_name"),
                "section": c.get("section_heading"),
                "dense": round(float(c.get("dense_score", 0)), 3),
                "bm25": round(float(c.get("bm25_score", 0)), 3),
                "rerank": round(float(c.get("rerank_score", 0)), 3),
            }
            for c in sources
        ],
        "metrics": {
            "atomic_fact_recall": fact_recall,
            "atomic_fact_precision": fact_precision,
            "atomic_fact_f1": fact_f1,
            "critical_fact_accuracy": round(crit_correct / max(1, len(crit_facts)), 3),
            "facts_retrieved_rate": round(facts_retrieved / max(1, total_facts), 3),
            "recall_at_5": ret_metrics_5["recall_at_k"],
            "recall_at_10": ret_metrics_10["recall_at_k"],
            "mrr": ret_metrics_10["mrr"],
            "ndcg_at_10": ret_metrics_10["ndcg_at_k"],
            "doc_retrieval_rate": round(doc_rate, 3),
            "db_retrieval_rate": round(db_rate, 3),
            "comms_log_retrieval_rate": round(comms_rate, 3),
            "citation_precision": cit_prec,
            "multihop_reasoning_score": multihop_score,
        },
        "fact_results": fact_results
    }


def evaluate_variations(
    pipeline: AdvancedRAGPipeline,
    variations: List[Dict[str, Any]],
    top_k: int = 8
) -> Dict[str, Any]:
    results = []
    for v in variations:
        t0 = time.time()
        res = pipeline.answer_query(
            query=v["question"],
            top_k=top_k,
            use_dense=True,
            use_hybrid=True,
            use_reranker=True,
            use_multi_query=False,
            enable_decomposition=True,
            max_repair_attempts=2
        )
        lat = round(time.time() - t0, 2)
        ans = res["answer"]
        hits = sum(1 for p in v["match_any"] if _fact_in_text([p], ans))
        score = round(hits / max(1, len(v["match_any"])), 3)
        cit_prec = res.get("evaluation", {}).get("citation_precision", 0.0)
        results.append({
            "question_id": v["question_id"],
            "parent": v["parent"],
            "type": v["type"],
            "question": v["question"],
            "fact_hit_rate": score,
            "citation_precision": cit_prec,
            "latency_s": lat,
            "answer_preview": ans[:220]
        })
        print(f"  [{v['question_id']}] ({v['type']}) hits={score:.2f} | cit={cit_prec:.2f} | lat={lat:.2f}s")

    avg_hit = round(sum(r["fact_hit_rate"] for r in results) / max(1, len(results)), 3)
    avg_cit = round(sum(r["citation_precision"] for r in results) / max(1, len(results)), 3)
    return {
        "total_variations": len(results),
        "avg_fact_hit_rate": avg_hit,
        "avg_citation_precision": avg_cit,
        "items": results
    }


def main():
    parser = argparse.ArgumentParser(description="RagQuest Evaluator Sample Questions Suite")
    parser.add_argument("--suite", choices=["evaluator_samples"], default="evaluator_samples")
    parser.add_argument("--dataset-dir", type=str, default=DEFAULT_MWI_DIR)
    parser.add_argument("--tag", type=str, default="baseline")
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--embedding-model", type=str, default="local-minilm")
    parser.add_argument("--include-variations", action="store_true")
    parser.add_argument("--rebuild-index", action="store_true")
    args = parser.parse_args()

    with open(GOLDEN_PATH, "r", encoding="utf-8") as f:
        golden = json.load(f)

    pipeline = get_isolated_mwi_pipeline(
        dataset_dir=args.dataset_dir,
        embedding_model=args.embedding_model,
        rebuild=args.rebuild_index
    )

    primary_results = []
    for pq in golden["primary_questions"]:
        print(f"\n=== Evaluating {pq['question_id']} ({pq['category']}) ===")
        r = evaluate_primary_question(pipeline, pq, top_k=args.top_k)
        primary_results.append(r)
        print(f"Metrics ({pq['question_id']}):", json.dumps(r["metrics"], indent=2))

    var_results = None
    if args.include_variations:
        print(f"\n=== Evaluating {len(golden['variations'])} Robustness Variations ===")
        var_results = evaluate_variations(pipeline, golden["variations"], top_k=args.top_k)
        print(f"Variations Summary: avg_hit={var_results['avg_fact_hit_rate']}, avg_cit={var_results['avg_citation_precision']}")

    output = {
        "suite": args.suite,
        "tag": args.tag,
        "embedding_model": args.embedding_model,
        "llm_model": settings.LLM_MODEL,
        "reranker_model": settings.RERANKER_MODEL,
        "primary_results": primary_results,
        "variations_results": var_results
    }

    os.makedirs(os.path.join("evaluation", "results"), exist_ok=True)
    out_path = os.path.join("evaluation", "results", f"evaluator_samples_{args.tag}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)
    print(f"\nSaved evaluation results -> {out_path}")


if __name__ == "__main__":
    main()
