import logging
from typing import List, Dict, Any

logger = logging.getLogger(__name__)

class HybridFusion:
    """
    Combines Dense Vector Search and Sparse BM25 Keyword Search
    using Reciprocal Rank Fusion (RRF).
    """
    def __init__(self, rrf_k: int = 60, dense_weight: float = 1.0, bm25_weight: float = 1.0):
        self.rrf_k = rrf_k
        self.dense_weight = dense_weight
        self.bm25_weight = bm25_weight

    def fuse(
        self,
        dense_results: List[Dict[str, Any]],
        bm25_results: List[Dict[str, Any]],
        top_n: int = 20
    ) -> List[Dict[str, Any]]:
        """
        Computes RRF score for each unique chunk:
        RRF_Score(d) = sum_{m} w_m / (k + rank_m(d))
        """
        doc_map: Dict[str, Dict[str, Any]] = {}
        rrf_scores: Dict[str, float] = {}

        # 1. Process Dense Results
        for rank, item in enumerate(dense_results):
            cid = item["chunk_id"]
            if cid not in doc_map:
                doc_map[cid] = dict(item)
            else:
                doc_map[cid].update({
                    k: v for k, v in item.items() if doc_map[cid].get(k) is None
                })
            
            score_contribution = self.dense_weight / (self.rrf_k + rank + 1)
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + score_contribution
            doc_map[cid]["dense_rank"] = rank + 1
            doc_map[cid]["dense_score"] = item.get("dense_score", 0.0)

        # 2. Process BM25 Results
        for rank, item in enumerate(bm25_results):
            cid = item["chunk_id"]
            if cid not in doc_map:
                doc_map[cid] = dict(item)
            else:
                doc_map[cid].update({
                    k: v for k, v in item.items() if doc_map[cid].get(k) is None
                })

            score_contribution = self.bm25_weight / (self.rrf_k + rank + 1)
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + score_contribution
            doc_map[cid]["bm25_rank"] = rank + 1
            doc_map[cid]["bm25_score"] = item.get("bm25_score", 0.0)

        # 3. Sort by total RRF score descending
        sorted_cids = sorted(rrf_scores.keys(), key=lambda cid: rrf_scores[cid], reverse=True)
        top_cids = sorted_cids[:top_n]

        max_rrf = max(rrf_scores.values()) if rrf_scores else 1.0

        fused_results: List[Dict[str, Any]] = []
        for cid in top_cids:
            item = doc_map[cid]
            raw_rrf = rrf_scores[cid]
            norm_rrf = raw_rrf / max_rrf
            item["rrf_score"] = norm_rrf
            item["score"] = norm_rrf
            fused_results.append(item)

        return fused_results
