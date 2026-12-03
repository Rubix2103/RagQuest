import os
import json
import time
import math
import shutil
import argparse
import logging
from collections import defaultdict
from typing import List, Dict, Any, Optional
from dotenv import load_dotenv

load_dotenv()
logging.basicConfig(level=logging.WARNING, format="%(levelname)s:%(name)s:%(message)s")

from api.config import settings
from api.rag_pipeline import AdvancedRAGPipeline
from evaluation.metrics import RAGEvaluator
from evaluation.question_generator import generate_and_validate_questions

CONFIG_PRESETS: Dict[str, Dict[str, Any]] = {
    "A_dense_only": {
        "use_dense": True, "use_hybrid": False, "use_reranker": False,
        "enable_decomposition": False, "use_multi_query": False, "use_hyde": False,
        "max_repair_attempts": 0, "top_k": 5
    },
    "B_bm25_only": {
        "use_dense": False, "use_hybrid": True, "use_reranker": False,
        "enable_decomposition": False, "use_multi_query": False, "use_hyde": False,
        "max_repair_attempts": 0, "top_k": 5
    },
    "C_hybrid_no_rerank": {
        "use_dense": True, "use_hybrid": True, "use_reranker": False,
        "enable_decomposition": True, "use_multi_query": False, "use_hyde": False,
        "max_repair_attempts": 2, "top_k": 5
    },
    "D_hybrid_reranked": {
        "use_dense": True, "use_hybrid": True, "use_reranker": True,
        "enable_decomposition": True, "use_multi_query": False, "use_hyde": False,
        "max_repair_attempts": 2, "top_k": 5
    },
    "D_no_decomp": {
        "use_dense": True, "use_hybrid": True, "use_reranker": True,
        "enable_decomposition": False, "use_multi_query": False, "use_hyde": False,
        "max_repair_attempts": 2, "top_k": 5
    },
    "D_with_multiquery": {
        "use_dense": True, "use_hybrid": True, "use_reranker": True,
        "enable_decomposition": True, "use_multi_query": True, "use_hyde": False,
        "max_repair_attempts": 2, "top_k": 5
    },
    "D_with_hyde": {
        "use_dense": True, "use_hybrid": True, "use_reranker": True,
        "enable_decomposition": True, "use_multi_query": False, "use_hyde": True,
        "max_repair_attempts": 2, "top_k": 5
    },
}


def build_isolated_pipeline(
    cache_dir: str,
    documents: List[Dict[str, Any]],
    embedding_model: str = "local-minilm",
    rebuild_index: bool = False
) -> AdvancedRAGPipeline:
    """Initializes an isolated RAG pipeline for a specific dataset split."""
    if rebuild_index and os.path.exists(cache_dir):
        shutil.rmtree(cache_dir, ignore_errors=True)

    os.makedirs(cache_dir, exist_ok=True)
    settings.DATA_DIR = cache_dir
    settings.CHROMA_DIR = os.path.join(cache_dir, "chroma")
    settings.BM25_DIR = os.path.join(cache_dir, "bm25")
    settings.EMBEDDING_MODEL = embedding_model

    pipeline = AdvancedRAGPipeline()
    existing_docs = {d["filename"] for d in pipeline.list_documents()}

    for doc in documents:
        fname = doc["filename"]
        if fname in existing_docs:
            continue
        with open(doc["path"], "rb") as f:
            raw = f.read()
        meta = pipeline.ingest_file(raw, fname)
        print(f"  [Ingested] {fname} ({meta['file_type']}): {meta['num_parent_chunks']}p / {meta['num_child_chunks']}c")

    return pipeline


def _recall_at_n(chunks: List[Dict[str, Any]], phrases: List[str], n: int) -> float:
    if not phrases:
        return 1.0
    texts = [(c.get("parent_text") or c.get("child_text") or "").lower() for c in chunks[:n]]
    hits = sum(1 for p in phrases if any(p.lower() in t for t in texts))
    return hits / len(phrases)


def _ndcg_at_n(chunks: List[Dict[str, Any]], phrases: List[str], n: int) -> float:
    if not phrases:
        return 1.0
    texts = [(c.get("parent_text") or c.get("child_text") or "").lower() for c in chunks[:n]]
    rels = [1 if any(p.lower() in t for p in phrases) else 0 for t in texts]
    dcg = sum(r / math.log2(i + 2) for i, r in enumerate(rels))
    idcg = sum(r / math.log2(i + 2) for i, r in enumerate(sorted(rels, reverse=True)))
    return (dcg / idcg) if idcg > 0 else 0.0


def evaluate_config(
    pipeline: AdvancedRAGPipeline,
    questions: List[Dict[str, Any]],
    config_name: str,
    cfg: Dict[str, Any],
    max_questions: Optional[int] = None,
    retrieval_only: bool = False
) -> Dict[str, Any]:
    subset = questions[:max_questions] if max_questions else questions
    print(f"\n>>> Evaluating '{config_name}' on {len(subset)} questions...")

    per_item_results: List[Dict[str, Any]] = []
    failures: List[Dict[str, Any]] = []

    for idx, qitem in enumerate(subset, 1):
        q = qitem["question"]
        phrases = qitem.get("evidence_phrases", [])
        should_abstain = qitem.get("should_abstain", False)

        # Retrieve with wider pool (top_k=10) for Recall@1/3/5/10, then answer with cfg["top_k"]
        t0 = time.time()
        ret_full = pipeline.retrieve_advanced(
            query=q,
            top_k=max(10, cfg["top_k"]),
            use_dense=cfg["use_dense"],
            use_hybrid=cfg["use_hybrid"],
            use_reranker=cfg["use_reranker"],
            use_multi_query=cfg["use_multi_query"],
            use_hyde=cfg["use_hyde"],
            enable_decomposition=cfg["enable_decomposition"],
            max_repair_attempts=cfg["max_repair_attempts"]
        )
        ret_chunks = ret_full["chunks"]

        if retrieval_only:
            latency = round(time.time() - t0, 2)
            r1 = _recall_at_n(ret_chunks, phrases, 1) if not should_abstain else None
            r3 = _recall_at_n(ret_chunks, phrases, 3) if not should_abstain else None
            r5 = _recall_at_n(ret_chunks, phrases, 5) if not should_abstain else None
            r10 = _recall_at_n(ret_chunks, phrases, 10) if not should_abstain else None
            ndcg5 = _ndcg_at_n(ret_chunks, phrases, 5) if not should_abstain else None
            ndcg10 = _ndcg_at_n(ret_chunks, phrases, 10) if not should_abstain else None
            mrr = RAGEvaluator.compute_retrieval_metrics(ret_chunks, phrases, k=10)["mrr"] if not should_abstain else None
            cov_score = RAGEvaluator.compute_subquestion_coverage(ret_full.get("coverage_state", []))
            per_item_results.append({
                "question_id": qitem["question_id"],
                "domain": qitem["domain"],
                "format": qitem["format"],
                "category": qitem["category"],
                "difficulty": qitem["difficulty"],
                "doc_length": qitem["doc_length"],
                "should_abstain": should_abstain,
                "recall_1": r1, "recall_3": r3, "recall_5": r5, "recall_10": r10,
                "mrr": mrr, "ndcg_5": ndcg5, "ndcg_10": ndcg10,
                "subq_coverage": cov_score,
                "completeness": r5 if r5 is not None else 1.0,
                "citation_precision": 1.0,
                "abstention_ok": None,
                "hallucinated": 0.0,
                "latency_s": latency
            })
            if not should_abstain and r5 < 0.5:
                failures.append({
                    "question_id": qitem["question_id"],
                    "category": qitem["category"],
                    "domain": qitem["domain"],
                    "format": qitem["format"],
                    "question": q,
                    "expected_phrases": phrases,
                    "failure_category": "Retrieval/Ranking failure (expected phrases missing in top-5)",
                    "top_retrieved": [
                        {
                            "file": c.get("source_filename"),
                            "sec": c.get("section_heading"),
                            "dense": round(float(c.get("dense_score", 0)), 3),
                            "bm25": round(float(c.get("bm25_score", 0)), 3),
                            "rerank": round(float(c.get("rerank_score", 0)), 3),
                        }
                        for c in ret_chunks[:3]
                    ]
                })
            if idx % 20 == 0 or idx == len(subset):
                print(f"  Progress: {idx}/{len(subset)} evaluated (retrieval-only)")
            continue

        res = pipeline.answer_query(
            query=q,
            top_k=cfg["top_k"],
            use_dense=cfg["use_dense"],
            use_hybrid=cfg["use_hybrid"],
            use_reranker=cfg["use_reranker"],
            use_multi_query=cfg["use_multi_query"],
            use_hyde=cfg["use_hyde"],
            enable_decomposition=cfg["enable_decomposition"],
            max_repair_attempts=cfg["max_repair_attempts"],
            debug=True
        )
        latency = round(time.time() - t0, 2)

        answer = res["answer"]
        ans_lower = answer.lower()
        is_refusal = "cannot find the answer to this in the provided documents" in ans_lower
        abstain_signals = is_refusal or "not specified" in ans_lower or "does not specify" in ans_lower or "does not contain" in ans_lower

        if should_abstain:
            is_adversarial = (qitem.get("category") == "Adversarial")
            premise_corrected = is_adversarial and (
                len(res.get("sources", [])) > 0
                and res.get("evaluation", {}).get("citation_precision", 0.0) > 0.0
                and any(w in ans_lower for w in ("0%", "not ", "no ", "instead", "rather than", "however", "contrary"))
            )
            abstention_ok = 1.0 if (abstain_signals or premise_corrected) else 0.0
            hallucinated = 1.0 if not (abstain_signals or premise_corrected) else 0.0
            completeness = abstention_ok
            cit_prec = 1.0 if abstention_ok else 0.0
            r1 = r3 = r5 = r10 = mrr = ndcg5 = ndcg10 = None
        else:
            r1 = _recall_at_n(ret_chunks, phrases, 1)
            r3 = _recall_at_n(ret_chunks, phrases, 3)
            r5 = _recall_at_n(ret_chunks, phrases, 5)
            r10 = _recall_at_n(ret_chunks, phrases, 10)
            ndcg5 = _ndcg_at_n(ret_chunks, phrases, 5)
            ndcg10 = _ndcg_at_n(ret_chunks, phrases, 10)
            mrr = RAGEvaluator.compute_retrieval_metrics(ret_chunks, phrases, k=10)["mrr"]

            # Deterministic completeness: fraction of evidence phrases or key tokens reflected in answer
            hits = sum(1 for p in phrases if p.lower() in ans_lower)
            if hits == 0 and not is_refusal:
                # Token-level overlap fallback for valid paraphrases
                p_tokens = set(" ".join(phrases).lower().split())
                matched_toks = sum(1 for t in p_tokens if len(t) > 3 and t in ans_lower)
                completeness = min(1.0, matched_toks / max(1, len([t for t in p_tokens if len(t) > 3])))
            else:
                completeness = hits / max(1, len(phrases))

            cit_prec = res.get("evaluation", {}).get("citation_precision", 0.0)
            abstention_ok = None
            hallucinated = 1.0 if (is_refusal is False and cit_prec == 0.0 and completeness == 0.0) else 0.0

        cov_score = RAGEvaluator.compute_subquestion_coverage(res.get("coverage_state", []))

        record = {
            "question_id": qitem["question_id"],
            "domain": qitem["domain"],
            "format": qitem["format"],
            "category": qitem["category"],
            "difficulty": qitem["difficulty"],
            "doc_length": qitem["doc_length"],
            "should_abstain": should_abstain,
            "recall_1": r1, "recall_3": r3, "recall_5": r5, "recall_10": r10,
            "mrr": mrr, "ndcg_5": ndcg5, "ndcg_10": ndcg10,
            "subq_coverage": cov_score,
            "completeness": round(completeness, 3),
            "citation_precision": round(cit_prec, 3),
            "abstention_ok": abstention_ok,
            "hallucinated": hallucinated,
            "latency_s": latency
        }
        per_item_results.append(record)

        # Automatic Failure Analysis
        failed = (should_abstain and abstention_ok == 0.0) or (not should_abstain and (r5 < 0.5 or completeness < 0.5))
        if failed:
            cause = RAGEvaluator.analyze_failure(phrases, res.get("sources", []), answer, should_abstain)
            failures.append({
                "question_id": qitem["question_id"],
                "category": qitem["category"],
                "domain": qitem["domain"],
                "format": qitem["format"],
                "question": q,
                "expected_answer": qitem.get("expected_answer"),
                "actual_answer": answer[:300],
                "expected_phrases": phrases,
                "failure_category": cause,
                "top_retrieved": [
                    {
                        "file": c.get("source_filename"),
                        "sec": c.get("section_heading"),
                        "dense": round(float(c.get("dense_score", 0)), 3),
                        "bm25": round(float(c.get("bm25_score", 0)), 3),
                        "rerank": round(float(c.get("rerank_score", 0)), 3),
                    }
                    for c in res.get("sources", [])[:3]
                ]
            })

        if idx % 10 == 0 or idx == len(subset):
            print(f"  Progress: {idx}/{len(subset)} evaluated")

    def _avg(key: str) -> float:
        vals = [r[key] for r in per_item_results if r[key] is not None]
        return round(sum(vals) / len(vals), 3) if vals else 0.0

    def _group_avg(group_key: str) -> Dict[str, Dict[str, Any]]:
        groups = defaultdict(list)
        for r in per_item_results:
            groups[r[group_key]].append(r)
        out = {}
        for g_val, items in sorted(groups.items()):
            r5s = [x["recall_5"] for x in items if x["recall_5"] is not None]
            ab_ok = [x["abstention_ok"] for x in items if x["abstention_ok"] is not None]
            out[g_val] = {
                "count": len(items),
                "recall_5": round(sum(r5s) / len(r5s), 3) if r5s else None,
                "completeness": round(sum(x["completeness"] for x in items) / len(items), 3),
                "citation_precision": round(sum(x["citation_precision"] for x in items) / len(items), 3),
                "abstention_accuracy": round(sum(ab_ok) / len(ab_ok), 3) if ab_ok else None,
            }
        return out

    summary = {
        "config_name": config_name,
        "total_questions": len(per_item_results),
        "metrics": {
            "Recall@1": _avg("recall_1"),
            "Recall@3": _avg("recall_3"),
            "Recall@5": _avg("recall_5"),
            "Recall@10": _avg("recall_10"),
            "MRR": _avg("mrr"),
            "NDCG@5": _avg("ndcg_5"),
            "NDCG@10": _avg("ndcg_10"),
            "Subq_Coverage": _avg("subq_coverage"),
            "Answer_Completeness": _avg("completeness"),
            "Citation_Precision": _avg("citation_precision"),
            "Abstention_Accuracy": _avg("abstention_ok"),
            "Hallucination_Rate": _avg("hallucinated"),
            "Avg_Latency_s": _avg("latency_s"),
        },
        "by_domain": _group_avg("domain"),
        "by_format": _group_avg("format"),
        "by_category": _group_avg("category"),
        "by_difficulty": _group_avg("difficulty"),
        "by_doc_length": _group_avg("doc_length"),
        "failures_count": len(failures),
        "failures": failures
    }
    return summary


def main():
    parser = argparse.ArgumentParser(description="RagQuest Automated Generalization Evaluation CLI")
    parser.add_argument("--split", choices=["dev", "val", "held_out"], default="dev")
    parser.add_argument("--dataset-dir", type=str, default=None, help="Optional arbitrary directory of documents")
    parser.add_argument("--config", type=str, default="D_hybrid_reranked")
    parser.add_argument("--embedding-model", type=str, default="local-minilm")
    parser.add_argument("--questions-per-doc", type=int, default=6)
    parser.add_argument("--max-questions", type=int, default=None)
    parser.add_argument("--generate-questions", action="store_true")
    parser.add_argument("--run-benchmark", action="store_true")
    parser.add_argument("--retrieval-only", action="store_true")
    parser.add_argument("--rebuild-index", action="store_true")
    args = parser.parse_args()

    if args.dataset_dir:
        exp_name = os.path.basename(os.path.abspath(args.dataset_dir))
        docs = []
        for root, _, files in os.walk(args.dataset_dir):
            for f in sorted(files):
                if f.startswith("."):
                    continue
                fp = os.path.join(root, f)
                docs.append({
                    "doc_id": os.path.splitext(f)[0],
                    "filename": f,
                    "path": fp,
                    "domain": "Custom",
                    "format": os.path.splitext(f)[1].lstrip(".").upper(),
                    "source_type": "custom",
                    "size_bytes": os.path.getsize(fp)
                })
    else:
        exp_name = args.split
        with open(os.path.join("evaluation", "generalization_manifest.json"), "r", encoding="utf-8") as f:
            manifest = json.load(f)
        docs = [d for d in manifest["documents"] if d["split"] == args.split]

    q_path = os.path.join("evaluation", "benchmarks", f"{exp_name}_questions.json")
    questions = generate_and_validate_questions(
        documents=docs,
        output_path=q_path,
        questions_per_doc=args.questions_per_doc,
        force_regen=args.generate_questions and not os.path.exists(q_path)
    )
    print(f"Benchmark '{exp_name}': {len(docs)} docs, {len(questions)} validated questions.")

    if not args.run_benchmark:
        return

    cache_dir = os.path.join("evaluation", ".cache", exp_name)
    pipeline = build_isolated_pipeline(
        cache_dir=cache_dir,
        documents=docs,
        embedding_model=args.embedding_model,
        rebuild_index=args.rebuild_index
    )

    configs_to_run = list(CONFIG_PRESETS.keys())[:4] if args.config == "all_ablations" else [args.config]
    os.makedirs(os.path.join("evaluation", "results"), exist_ok=True)

    for cfg_name in configs_to_run:
        cfg = CONFIG_PRESETS[cfg_name]
        report = evaluate_config(
            pipeline, questions, cfg_name, cfg,
            max_questions=args.max_questions,
            retrieval_only=args.retrieval_only
        )
        out_file = os.path.join("evaluation", "results", f"{exp_name}_{cfg_name}.json")
        with open(out_file, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        print(f"\n[{exp_name} | {cfg_name}] Metrics:", json.dumps(report["metrics"], indent=2))
        print(f"Saved detailed report -> {out_file}")


if __name__ == "__main__":
    main()
