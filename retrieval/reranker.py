import logging
from typing import List, Dict, Any, Optional

logger = logging.getLogger(__name__)

class CrossEncoderReranker:
    """
    Reranks fused candidate passages using a Cross-Encoder model.
    Cross-encoders process query and passage jointly through full self-attention,
    achieving far higher precision than bi-encoder dot products.
    """
    def __init__(self, model_name: str = "ms-marco-TinyBERT-L-2-v2"):
        self.model_name = model_name
        self.ranker = None
        self._init_ranker()

    def _init_ranker(self):
        try:
            from flashrank import Ranker
            self.ranker = Ranker(model_name=self.model_name)
            logger.info(f"Initialized FlashRank CrossEncoder with model: {self.model_name}")
        except Exception as e:
            logger.warning(f"Could not initialize FlashRank: {e}. Will use score fallback.")
            self.ranker = None

    def rerank(
        self,
        query: str,
        candidates: List[Dict[str, Any]],
        top_k: int = 5
    ) -> List[Dict[str, Any]]:
        """
        Reranks candidate chunks and returns the top-K highest precision chunks.
        """
        if not candidates:
            return []

        if len(candidates) <= 1:
            return candidates

        if not self.ranker:
            # Fallback: Sort by existing composite/RRF score
            sorted_candidates = sorted(
                candidates,
                key=lambda x: x.get("score", x.get("rrf_score", 0.0)),
                reverse=True
            )
            return sorted_candidates[:top_k]

        try:
            from flashrank import RerankRequest
            # Prepare passages format for FlashRank
            passages = []
            for idx, c in enumerate(candidates):
                # Use parent_text or child_text for scoring
                text_to_score = c.get("child_text") or c.get("parent_text") or ""
                passages.append({
                    "id": idx,
                    "text": text_to_score,
                    "meta": c
                })

            rerank_req = RerankRequest(query=query, passages=passages)
            ranked_results = self.ranker.rerank(rerank_req)

            # Blend FlashRank score with RRF score so near-zero TinyBERT logits
            # on multi-part queries do not discard strong Hybrid RRF matches.
            output: List[Dict[str, Any]] = []
            for item in ranked_results:
                orig_candidate = item["meta"]
                rerank_score = float(item.get("score", 0.0))
                rrf_score = float(orig_candidate.get("rrf_score", orig_candidate.get("score", 0.0)))
                blended_score = (0.35 * rerank_score) + (0.65 * rrf_score)
                orig_candidate["rerank_score"] = rerank_score
                orig_candidate["score"] = blended_score
                output.append(orig_candidate)

            output.sort(key=lambda x: x["score"], reverse=True)
            return output[:top_k]
        except Exception as e:
            logger.error(f"Error during cross-encoder rerank: {e}. Falling back to RRF sorting.")
            sorted_candidates = sorted(
                candidates,
                key=lambda x: x.get("score", x.get("rrf_score", 0.0)),
                reverse=True
            )
            return sorted_candidates[:top_k]
