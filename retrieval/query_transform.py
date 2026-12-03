import os
import re
import logging
from typing import List, Dict, Optional

logger = logging.getLogger(__name__)

class QueryTransformer:
    """
    Handles Conversational Contextualization, Multi-Query Expansion, and HyDE.
    Ensures queries are standalone, unambiguous, and cover diverse linguistic variants.
    """
    def __init__(self, api_key: Optional[str] = None, model_name: str = "gemini-3.5-flash-lite"):
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        self.model_name = model_name
        self.client = None
        self._init_client()

    def _init_client(self):
        if self.api_key:
            try:
                from google import genai
                self.client = genai.Client(api_key=self.api_key)
            except Exception as e:
                logger.warning(f"Could not init GenAI client for QueryTransformer: {e}")
                self.client = None

    def contextualize_query(self, query: str, chat_history: List[Dict[str, str]]) -> str:
        """
        Rewrites a conversational follow-up query into a standalone, context-complete query
        by resolving pronouns and referring expressions based on chat history.
        """
        if not chat_history:
            return query.strip()

        # Check if query likely has pronouns/referring expressions
        pronoun_pattern = r"\b(it|its|they|them|their|this|that|these|those|he|she|him|her|former|latter|above|same)\b"
        has_pronoun = bool(re.search(pronoun_pattern, query, re.IGNORECASE))
        is_short_followup = len(query.split()) < 7

        if not (has_pronoun or is_short_followup):
            return query.strip()

        if self.client:
            try:
                # Format recent history (last 4 turns)
                history_str = ""
                for msg in chat_history[-4:]:
                    role = msg.get("role", "user")
                    content = msg.get("content", "")[:300]
                    history_str += f"{role.upper()}: {content}\n"

                prompt = f"""Given the following conversation history and a follow-up question, rewrite the follow-up question to be a standalone, self-contained search query. 
Do NOT answer the question. Only output the rewritten question without explanations.

Conversation History:
{history_str}

Follow-up Question: {query}

Standalone Query:"""

                res = self.client.models.generate_content(
                    model=self.model_name,
                    contents=prompt
                )
                rewritten = res.text.strip().strip('"').strip("'")
                if rewritten and len(rewritten) > 3:
                    logger.info(f"Contextualized query '{query}' -> '{rewritten}'")
                    return rewritten
            except Exception as e:
                logger.warning(f"Query contextualization failed: {e}. Using raw query.")

        return query.strip()

    def expand_multi_queries(self, query: str, n: int = 3) -> List[str]:
        """
        Generates N alternative phrasing variants of the query to broaden recall.
        Always includes original query as first item.
        """
        queries = [query.strip()]
        if not self.client:
            return queries

        try:
            prompt = f"""You are an expert AI retrieval assistant. Generate {n} alternative search queries from different perspectives or with synonymous terminology for the following user question.
Ensure the variations capture specific keywords, acronyms, and intent.
Provide ONLY {n} queries, one per line. Do not number them and do not provide explanations.

User Question: {query}"""

            res = self.client.models.generate_content(
                model=self.model_name,
                contents=prompt
            )
            lines = [line.strip().lstrip("-").lstrip("1234567890.").strip() for line in res.text.split("\n")]
            for l in lines:
                if l and len(l) > 3 and l.lower() != query.lower() and l not in queries:
                    queries.append(l)
                    if len(queries) >= n + 1:
                        break
        except Exception as e:
            logger.warning(f"Multi-query expansion error: {e}")

        return queries

    def generate_hyde(self, query: str) -> Optional[str]:
        """
        Generates a hypothetical document snippet answering the query (HyDE)
        to assist in capturing conceptual similarity.
        """
        if not self.client:
            return None

        try:
            prompt = f"""Write a brief, factual paragraph that would directly answer this question, formatted like an excerpt from a professional reference document or report. Do not include introductory remarks.

Question: {query}"""

            res = self.client.models.generate_content(
                model=self.model_name,
                contents=prompt
            )
            hyde_doc = res.text.strip()
            return hyde_doc if len(hyde_doc) > 20 else None
        except Exception as e:
            logger.warning(f"HyDE generation failed: {e}")
            return None
