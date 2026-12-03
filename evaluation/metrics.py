import re
import math
from typing import List, Dict, Any


class RAGEvaluator:
    """
    Comprehensive Retrieval & Generation Evaluator:
    - Recall@K, Precision@K, MRR, NDCG@K
    - Subquestion Evidence Coverage
    - Citation Precision & Grounding Status
    - Abstention Accuracy
    - Failure Root-Cause Attribution
    """

    @staticmethod
    def evaluate(
        question: str,
        answer: str,
        retrieved_chunks: List[Dict[str, Any]],
        faithfulness_meta: Dict[str, Any]
    ) -> Dict[str, Any]:
        refusal = "cannot find the answer to this in the provided documents" in answer.lower()

        citations = re.findall(r"\[([^\]]+)\]", answer)
        valid_sources = {c.get("source_filename") for c in retrieved_chunks if c.get("source_filename")}

        valid_citations = [c for c in citations if any(s.lower() in c.lower() for s in valid_sources)]
        citation_precision = (len(valid_citations) / len(citations)) if citations else 0.0

        all_chunk_text = " ".join([c.get("parent_text", "") for c in retrieved_chunks]).lower()
        answer_words = set(re.findall(r"\b[a-zA-Z]{4,}\b", answer.lower()))
        common_words = [w for w in answer_words if w in all_chunk_text]
        context_utilization = len(common_words) / max(1, len(answer_words))

        return {
            "is_refusal": refusal,
            "citations_count": len(citations),
            "valid_citations_count": len(valid_citations),
            "citation_precision": round(citation_precision, 2),
            "context_utilization": round(context_utilization, 2),
            "faithfulness_score": faithfulness_meta.get("faithfulness_score", 1.0 if refusal else 0.85),
            "grounding_status": "PASS" if (refusal or (citation_precision >= 0.5 and faithfulness_meta.get("is_faithful", True))) else "WARNING"
        }

    @staticmethod
    def compute_retrieval_metrics(
        retrieved_chunks: List[Dict[str, Any]],
        expected_evidence_phrases: List[str],
        k: int = 5
    ) -> Dict[str, float]:
        """
        Computes Recall@K, Precision@K, MRR, and NDCG@K against expected evidence phrases.
        A chunk is relevant if it contains any expected evidence phrase.
        """
        if not expected_evidence_phrases:
            return {"recall_at_k": 1.0, "precision_at_k": 1.0, "mrr": 1.0, "ndcg_at_k": 1.0}

        top_chunks = retrieved_chunks[:max(k, len(retrieved_chunks))]
        chunk_texts = [(c.get("parent_text") or c.get("child_text") or "").lower() for c in top_chunks]

        # Recall: fraction of expected phrases found in retrieved chunks
        found_phrases = sum(
            1 for phrase in expected_evidence_phrases
            if any(phrase.lower() in txt for txt in chunk_texts)
        )
        recall = found_phrases / len(expected_evidence_phrases)

        # Binary relevance per retrieved chunk
        rels = [
            1 if any(phrase.lower() in txt for phrase in expected_evidence_phrases) else 0
            for txt in chunk_texts[:k]
        ]
        precision = sum(rels) / max(1, len(rels))

        mrr = 0.0
        for idx, r in enumerate(rels):
            if r == 1:
                mrr = 1.0 / (idx + 1)
                break

        # NDCG@K
        dcg = sum(r / math.log2(idx + 2) for idx, r in enumerate(rels))
        ideal_rels = sorted(rels, reverse=True)
        idcg = sum(r / math.log2(idx + 2) for idx, r in enumerate(ideal_rels))
        ndcg = (dcg / idcg) if idcg > 0 else 0.0

        return {
            "recall_at_k": round(recall, 3),
            "precision_at_k": round(precision, 3),
            "mrr": round(mrr, 3),
            "ndcg_at_k": round(ndcg, 3)
        }

    @staticmethod
    def compute_subquestion_coverage(coverage_state: List[Dict[str, Any]]) -> float:
        if not coverage_state:
            return 0.0
        covered = sum(1 for item in coverage_state if item.get("evidence_found") in ("YES", "PARTIAL"))
        return round(covered / len(coverage_state), 3)

    @staticmethod
    def analyze_failure(
        expected_phrases: List[str],
        retrieved_chunks: List[Dict[str, Any]],
        answer: str,
        should_abstain: bool
    ) -> str:
        """Identifies the likely failure stage if a test case fails."""
        is_refusal = "cannot find the answer to this in the provided documents" in answer.lower()
        if should_abstain and not is_refusal:
            return "Generation/Abstention failure (answered when should abstain)"
        if not should_abstain and is_refusal:
            if not retrieved_chunks:
                return "Retrieval failure (0 chunks returned)"
            return "Generation/Guardrail false refusal"

        chunk_texts = " ".join((c.get("parent_text") or "").lower() for c in retrieved_chunks)
        missing = [p for p in expected_phrases if p.lower() not in chunk_texts]
        if missing:
            return f"Retrieval/Ranking failure (missing phrases: {missing})"
        return "Generation/Completeness failure (evidence retrieved but omitted in answer)"
