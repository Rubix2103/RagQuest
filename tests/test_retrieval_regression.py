import os
import json
import time
import logging
from typing import List, Dict, Any
from dotenv import load_dotenv

load_dotenv()
logging.disable(logging.WARNING)

from api.rag_pipeline import AdvancedRAGPipeline
from evaluation.metrics import RAGEvaluator


def evaluate_mode(
    pipeline: AdvancedRAGPipeline,
    dataset: List[Dict[str, Any]],
    mode_name: str,
    use_hybrid: bool,
    use_reranker: bool,
    enable_decomposition: bool
) -> Dict[str, Any]:
    print(f"\n=== Running Evaluation Mode: {mode_name} ===")
    recalls = []
    mrrs = []
    coverages = []
    completeness_scores = []
    citation_precisions = []
    abstention_correct = 0
    abstention_total = 0
    latencies = []
    failures = []

    for item in dataset:
        qid = item["id"]
        question = item["question"]
        expected = item["expected_phrases"]
        should_abstain = item["should_abstain"]

        t0 = time.time()
        res = pipeline.answer_query(
            query=question,
            top_k=5,
            use_hybrid=use_hybrid,
            use_reranker=use_reranker,
            use_multi_query=False,
            enable_decomposition=enable_decomposition,
            debug=True
        )
        lat = time.time() - t0
        latencies.append(lat)

        answer = res["answer"]
        sources = res["sources"]
        cov_state = res.get("coverage_state", [])
        eval_meta = res.get("evaluation", {})
        is_refusal = "cannot find the answer to this in the provided documents" in answer.lower()

        if should_abstain:
            abstention_total += 1
            if is_refusal or "not specified" in answer.lower() or "does not specify" in answer.lower():
                abstention_correct += 1
                completeness_scores.append(1.0)
            else:
                completeness_scores.append(0.0)
                failures.append((qid, "Should have abstained but answered"))
        else:
            ret_metrics = RAGEvaluator.compute_retrieval_metrics(sources, expected, k=len(sources) or 5)
            recalls.append(ret_metrics["recall_at_k"])
            mrrs.append(ret_metrics["mrr"])

            ans_lower = answer.lower()
            ans_hits = sum(1 for p in expected if p.lower() in ans_lower)
            comp = ans_hits / max(1, len(expected))
            completeness_scores.append(comp)

            citation_precisions.append(eval_meta.get("citation_precision", 0.0))

            if comp < 0.7:
                reason = RAGEvaluator.analyze_failure(expected, sources, answer, should_abstain)
                failures.append((qid, f"completeness={comp:.2f} | {reason}"))

        cov_score = RAGEvaluator.compute_subquestion_coverage(cov_state)
        coverages.append(cov_score)

        print(
            f"  [{qid}] lat={lat:.2f}s | recall={recalls[-1] if not should_abstain else 'N/A'} | "
            f"cov={cov_score:.2f} | comp={completeness_scores[-1]:.2f} | refusal={is_refusal}"
        )

    summary = {
        "mode": mode_name,
        "avg_recall": round(sum(recalls) / max(1, len(recalls)), 3),
        "avg_mrr": round(sum(mrrs) / max(1, len(mrrs)), 3),
        "avg_subq_coverage": round(sum(coverages) / max(1, len(coverages)), 3),
        "avg_completeness": round(sum(completeness_scores) / max(1, len(completeness_scores)), 3),
        "avg_citation_precision": round(sum(citation_precisions) / max(1, len(citation_precisions)), 3),
        "abstention_accuracy": round(abstention_correct / max(1, abstention_total), 3),
        "avg_latency_s": round(sum(latencies) / max(1, len(latencies)), 2),
        "failures": failures
    }
    return summary


def main():
    import sys
    after_only = "--after-only" in sys.argv

    with open("evaluation/hr_benchmark_dataset.json", "r", encoding="utf-8") as f:
        dataset = json.load(f)

    pipeline = AdvancedRAGPipeline()
    docs = pipeline.list_documents()
    assert any("human-resources-policy-manual" in d["filename"] for d in docs), \
        "HR Policy Manual must be indexed in data/ before running regression."

    before = None
    if not after_only:
        before = evaluate_mode(
            pipeline, dataset,
            mode_name="BEFORE (Dense-Only Naive Top-5)",
            use_hybrid=False, use_reranker=False, enable_decomposition=False
        )

    after = evaluate_mode(
        pipeline, dataset,
        mode_name="AFTER (Decomposed + Hybrid RRF + FlashRank + Repair)",
        use_hybrid=True, use_reranker=True, enable_decomposition=True
    )

    if before:
        print("\n================ BEFORE vs AFTER SUMMARY ================")
        print(f"{'Metric':<28} | {'Before':>10} | {'After':>10}")
        print("-" * 55)
        for key, label in [
            ("avg_recall", "Recall@K"),
            ("avg_mrr", "MRR"),
            ("avg_subq_coverage", "Subquestion Coverage"),
            ("avg_completeness", "Answer Completeness"),
            ("avg_citation_precision", "Citation Accuracy"),
            ("abstention_accuracy", "Abstention Accuracy"),
            ("avg_latency_s", "Avg Latency (s)"),
        ]:
            print(f"{label:<28} | {before[key]:>10} | {after[key]:>10}")
    else:
        print("\n================ AFTER SUMMARY ================")
        for k, v in after.items():
            if k != "failures":
                print(f"  {k}: {v}")

    if after["failures"]:
        print("\nRemaining Failures in AFTER mode:")
        for qid, msg in after["failures"]:
            print(f"  - {qid}: {msg}")


if __name__ == "__main__":
    main()
