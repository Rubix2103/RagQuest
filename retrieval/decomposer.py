import os
import re
import json
import logging
from typing import List, Dict, Any, Optional
from generation.llm import GeminiLLMClient

logger = logging.getLogger(__name__)

class QueryDecomposer:
    """
    Detects multi-part/multi-hop questions and decomposes them into atomic subqueries.
    Also generates bounded retrieval-repair queries for unanswered subqueries.
    """
    def __init__(self, llm_client: Optional[GeminiLLMClient] = None):
        self.llm = llm_client or GeminiLLMClient(model_name="gemini-3.5-flash-lite", temperature=0.0)

    @staticmethod
    def is_complex_query(query: str) -> bool:
        """Fast heuristic to detect multi-part or multi-requirement questions without an LLM call."""
        q = query.strip()
        if q.count("?") >= 2:
            return True
        if q.count(",") >= 2 and (" and " in q.lower() or " or " in q.lower()):
            return True
        # Two distinct clauses joined by 'and' / ';' with > 10 words
        words = q.split()
        if len(words) >= 12 and (";" in q or re.search(r"\b(and|also|as well as|plus|including)\b", q, re.IGNORECASE)):
            return True
        return False

    def decompose(self, query: str, max_subqueries: int = 12) -> List[str]:
        """
        Breaks a complex multi-part question into independent atomic subqueries.
        Returns [query] immediately for simple single-intent questions.
        """
        q = query.strip()
        if not q:
            return []

        if not self.is_complex_query(q):
            return [q]

        prompt = f"""You are a query decomposition engine for an enterprise document retrieval system.
Break the following complex user question into independent, atomic sub-questions—one per distinct information requirement.

Rules:
1. Preserve all entities, constraints, and relationships (e.g., monetary amounts, timeframes, roles).
2. Each sub-question must be self-contained and clear enough for standalone document search.
3. Return ONLY a JSON array of strings (maximum {max_subqueries} items). Do not include markdown fences or explanations.

User Question: {q}"""

        try:
            raw = self.llm.generate(prompt=prompt, temperature=0.0)
            cleaned = re.sub(r"^```json\s*", "", raw.strip())
            cleaned = re.sub(r"\s*```$", "", cleaned).strip()
            items = json.loads(cleaned)
            if isinstance(items, list):
                subqueries = [str(s).strip() for s in items if str(s).strip()]
                if subqueries:
                    logger.info(f"Decomposed query into {len(subqueries)} subqueries.")
                    return subqueries[:max_subqueries]
        except Exception as e:
            logger.warning(f"LLM decomposition failed ({e}); falling back to rule-based split.")

        # Deterministic fallback: split on commas / 'and' / '?'
        parts = re.split(r"\?+|;\s*|\s+and\s+|,\s*", q)
        subqueries = [p.strip() for p in parts if len(p.strip()) > 4]
        return subqueries[:max_subqueries] if subqueries else [q]

    def generate_repair_queries(self, subquery: str, attempt: int = 1) -> List[str]:
        """
        Generates bounded alternative retrieval queries for an unanswered subquery.
        Attempt 1: Keyword & synonym/terminology reformulation.
        Attempt 2: Section-heading & numerical/rule phrasing.
        """
        if attempt == 1:
            # Fast keyword extraction + LLM reformulation
            prompt = f"""The initial document search for this question returned insufficient evidence.
Generate 2 short, high-recall alternative search queries using synonyms, policy/legal terminology, or section-heading keywords.
Return ONLY 2 lines, one query per line, no numbering.

Question: {subquery}"""
            try:
                raw = self.llm.generate(prompt=prompt, temperature=0.1)
                lines = [
                    line.strip().lstrip("-•1234567890.").strip()
                    for line in raw.split("\n")
                    if len(line.strip()) > 3
                ]
                if lines:
                    return lines[:2]
            except Exception as e:
                logger.warning(f"Repair query generation failed: {e}")

        # Deterministic fallback for Attempt 2 or LLM error: strip question words to pure keywords
        stripped = re.sub(
            r"\b(what|when|where|who|how|why|is|are|was|were|do|does|did|can|could|should|will|the|a|an|in|of|for|to|about|specify|specified|explain|describe)\b",
            " ",
            subquery,
            flags=re.IGNORECASE
        )
        keywords = " ".join(stripped.split())
        return [keywords] if keywords and keywords.lower() != subquery.lower() else [subquery]
