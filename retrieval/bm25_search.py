import os
import re
import json
import logging
from typing import List, Dict, Any, Optional
from rank_bm25 import BM25Okapi
from ingestion.chunker import Chunk

logger = logging.getLogger(__name__)

_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "being", "by", "can",
    "could", "did", "do", "does", "doing", "for", "from", "had", "has", "have",
    "having", "he", "her", "here", "hers", "him", "his", "how", "i", "if", "in",
    "into", "is", "it", "its", "may", "me", "might", "my", "of", "on", "or",
    "our", "ours", "shall", "she", "should", "so", "some", "such", "that", "the",
    "their", "theirs", "them", "then", "there", "these", "they", "this", "those",
    "to", "was", "we", "were", "what", "when", "where", "which", "who", "whom",
    "why", "will", "with", "would", "you", "your", "yours", "tell", "explain",
    "describe", "specify", "specified", "provide", "provided", "document", "documents"
}


class BM25SearchEngine:
    """
    Sparse keyword search indexer powered by BM25Okapi.
    Catches exact keywords, numerical values, codes, acronyms, and proper nouns
    that dense vector embeddings can overlook.
    """
    def __init__(self, persist_dir: str = "data/bm25"):
        self.persist_dir = persist_dir
        os.makedirs(self.persist_dir, exist_ok=True)
        self.index_file = os.path.join(self.persist_dir, "bm25_data.json")

        self.chunks_data: List[Dict[str, Any]] = []
        self.corpus_tokens: List[List[str]] = []
        self.bm25: Optional[BM25Okapi] = None
        self._load()

    def _tokenize(self, text: str) -> List[str]:
        # Preserve currency ($20), percentages (20%), numbers, acronyms, and hyphenated terms
        raw_tokens = re.findall(r"\$[0-9]+(?:\.[0-9]+)?|[0-9]+(?:\.[0-9]+)?%|[a-zA-Z0-9_\-\.]+", text.lower())
        tokens: List[str] = []
        for t in raw_tokens:
            if t in _STOPWORDS:
                continue
            tokens.append(t)
            # Also index bare numeric part for $20 -> 20 so both "$20" and "20" match
            if t.startswith("$") and len(t) > 1:
                tokens.append(t[1:])
            # Split snake_case / hyphenated identifiers (e.g., avg_pack_minutes -> avg, pack, minutes)
            if "_" in t or "-" in t:
                for part in re.split(r"[_\-]+", t):
                    if part and part not in _STOPWORDS and part != t:
                        tokens.append(part)
        return tokens

    def _load(self):
        if os.path.exists(self.index_file):
            try:
                with open(self.index_file, "r", encoding="utf-8") as f:
                    self.chunks_data = json.load(f)
                self.corpus_tokens = [
                    self._tokenize(f"{c.get('source_filename', '')} {c.get('section_heading', '')} {c['text']}")
                    for c in self.chunks_data
                ]
                if self.corpus_tokens:
                    self.bm25 = BM25Okapi(self.corpus_tokens)
                logger.info(f"Loaded {len(self.chunks_data)} documents into BM25 index.")
            except Exception as e:
                logger.error(f"Error loading BM25 index: {e}")
                self.chunks_data = []
                self.corpus_tokens = []
                self.bm25 = None
        else:
            self.chunks_data = []
            self.corpus_tokens = []
            self.bm25 = None

    def _save(self):
        try:
            with open(self.index_file, "w", encoding="utf-8") as f:
                json.dump(self.chunks_data, f, indent=2, ensure_ascii=False)
        except Exception as e:
            logger.error(f"Error saving BM25 index: {e}")

    def add_chunks(self, chunks: List[Chunk]):
        if not chunks:
            return

        for c in chunks:
            chunk_dict = c.to_dict()
            self.chunks_data.append(chunk_dict)
            self.corpus_tokens.append(
                self._tokenize(f"{c.source_filename} {c.section_heading} {c.text}")
            )

        self.bm25 = BM25Okapi(self.corpus_tokens)
        self._save()
        logger.info(f"Added {len(chunks)} chunks to BM25 index. Total: {len(self.chunks_data)}")

    def search(self, query: str, top_k: int = 15) -> List[Dict[str, Any]]:
        if not self.bm25 or not self.chunks_data:
            return []

        q_tokens = self._tokenize(query)
        if not q_tokens:
            return []

        scores = self.bm25.get_scores(q_tokens)

        # Boost exact numerical/currency matches and section heading matches
        q_nums = set(re.findall(r"\$?[0-9]+(?:\.[0-9]+)?%?", query.lower()))
        q_token_set = set(q_tokens)

        boosted_scores = []
        for idx, base_score in enumerate(scores):
            s = float(base_score)
            if s > 0.0:
                c = self.chunks_data[idx]
                sec_lower = (c.get("section_heading") or "").lower()
                sec_tokens = set(self._tokenize(sec_lower))
                if sec_tokens & q_token_set:
                    s *= 1.25
                if q_nums:
                    text_lower = c["text"].lower()
                    if any(num in text_lower for num in q_nums):
                        s *= 1.20
            boosted_scores.append(s)

        # Rank by boosted score descending
        ranked_indices = sorted(range(len(boosted_scores)), key=lambda i: boosted_scores[i], reverse=True)
        top_indices = ranked_indices[:top_k]

        max_score = max(boosted_scores) if len(boosted_scores) > 0 and max(boosted_scores) > 0 else 1.0

        results: List[Dict[str, Any]] = []
        for idx in top_indices:
            raw_score = float(boosted_scores[idx])
            if raw_score <= 0.0:
                continue
            norm_score = raw_score / max_score
            c = self.chunks_data[idx]
            results.append({
                "chunk_id": c["chunk_id"],
                "parent_id": c["parent_id"],
                "child_text": c["text"],
                "source_filename": c["source_filename"],
                "page_number": c.get("page_number"),
                "sheet_name": c.get("sheet_name"),
                "section_heading": c.get("section_heading", "General"),
                "element_type": c.get("element_type", "text"),
                "bm25_score": norm_score,
                "score": norm_score
            })
        return results

    def delete_by_source(self, filename: str) -> int:
        initial_len = len(self.chunks_data)
        filtered = [c for c in self.chunks_data if c["source_filename"] != filename]
        deleted_count = initial_len - len(filtered)
        if deleted_count > 0:
            self.chunks_data = filtered
            self.corpus_tokens = [self._tokenize(c["text"]) for c in self.chunks_data]
            if self.corpus_tokens:
                self.bm25 = BM25Okapi(self.corpus_tokens)
            else:
                self.bm25 = None
            self._save()
            logger.info(f"Removed {deleted_count} chunks from BM25 index for {filename}")
        return deleted_count

    def clear(self):
        self.chunks_data = []
        self.corpus_tokens = []
        self.bm25 = None
        self._save()
