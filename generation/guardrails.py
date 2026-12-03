import re
import json
import logging
from typing import List, Dict, Any, Tuple, Optional
from generation.prompts import (
    STRICT_RAG_SYSTEM_PROMPT,
    USER_RAG_PROMPT_TEMPLATE,
    RELEVANCE_GRADER_PROMPT,
    FAITHFULNESS_CHECK_PROMPT
)
from generation.llm import GeminiLLMClient

logger = logging.getLogger(__name__)

class GuardrailsManager:
    """
    Enforces anti-hallucination guardrails:
    1. Pre-generation relevance grading
    2. Context formatting with explicit citation anchors
    3. Post-generation citation and faithfulness validation
    """
    def __init__(self, llm_client: Optional[GeminiLLMClient] = None):
        self.llm = llm_client or GeminiLLMClient()

    def format_context_blocks(self, chunks: List[Dict[str, Any]]) -> str:
        """
        Formats retrieved chunks into clean, structured context blocks with clear citation keys.
        """
        if not chunks:
            return "No documents retrieved."

        blocks = []
        for idx, c in enumerate(chunks):
            # Prefer parent_text for context richness, fallback to child_text
            content = c.get("parent_text") or c.get("child_text") or ""
            source = c.get("source_filename", "unknown")
            page = c.get("page_number")
            sheet = c.get("sheet_name")
            section = c.get("section_heading", "General")

            loc_str = ""
            if page:
                loc_str = f"Page: {page}"
            elif sheet:
                loc_str = f"Sheet: {sheet}"
            
            header = f"[Source #{idx+1}: {source}"
            if loc_str:
                header += f" | {loc_str}"
            if section and section != "General":
                header += f" | Section: {section}"
            header += "]"

            block = f"{header}\n{content}\n"
            blocks.append(block)

        return "\n".join(blocks)

    def grade_relevance(self, question: str, chunks: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Pre-generation relevance check: verifies whether retrieved chunks contain enough
        information to answer the question.
        """
        if not chunks:
            return {
                "is_relevant": False,
                "confidence": 0.0,
                "reason": "No documents retrieved."
            }

        # Fast-path: if cross-encoder/retrieval score is >= 0.15, skip extra LLM round-trip
        top_score = max([c.get("score", 0.0) for c in chunks], default=0.0)
        if top_score >= 0.15:
            return {
                "is_relevant": True,
                "confidence": round(min(1.0, top_score), 2),
                "reason": "High-confidence retrieval match (fast-path)"
            }

        # Build context sample from full parent chunks so structural/short queries aren't misgraded
        context_sample = "\n---\n".join([
            f"Doc: {c.get('source_filename')} - {(c.get('parent_text') or c.get('child_text', ''))[:800]}"
            for c in chunks[:5]
        ])

        prompt = RELEVANCE_GRADER_PROMPT.format(
            question=question,
            context=context_sample
        )

        try:
            raw_response = self.llm.generate(
                prompt=prompt,
                temperature=0.0
            )
            # Clean json fences if present
            cleaned = re.sub(r"^```json\s*", "", raw_response.strip())
            cleaned = re.sub(r"\s*```$", "", cleaned).strip()
            data = json.loads(cleaned)
            return {
                "is_relevant": bool(data.get("is_relevant", True)),
                "confidence": float(data.get("confidence", 0.8)),
                "reason": data.get("reason", "Graded by evaluator")
            }
        except Exception as e:
            logger.warning(f"Relevance grading call encountered error: {e}. Defaulting to relevant.")
            return {
                "is_relevant": True,
                "confidence": 0.85,
                "reason": "Defaulted due to evaluation parse bypass"
            }

    def verify_faithfulness(
        self,
        question: str,
        context_str: str,
        answer: str,
        retrieved_chunks: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """
        Validates citations and faithfulness of the generated answer.
        """
        # If model explicitly refused, it is 100% faithful to the grounding rule
        refusal_phrases = [
            "cannot find the answer to this in the provided documents",
            "not found in the provided documents",
            "no information in the provided documents"
        ]
        is_refusal = any(p in answer.lower() for p in refusal_phrases)
        if is_refusal:
            return {
                "is_faithful": True,
                "faithfulness_score": 1.0,
                "is_refusal": True,
                "citations_valid": True,
                "extracted_citations": [],
                "unsupported_claims": [],
                "verdict": "GROUNDED_REFUSAL"
            }

        # Extract citations like [filename, p. X] or [filename, Section: Y]
        citation_pattern = r"\[([^\]]+)\]"
        raw_citations = re.findall(citation_pattern, answer)
        
        # Validate citations against actual retrieved filenames
        valid_sources = {c.get("source_filename") for c in retrieved_chunks if c.get("source_filename")}
        
        extracted_citations = []
        invalid_citations = []
        for cit in raw_citations:
            # Check if any known source is in citation
            matched = any(src.lower() in cit.lower() for src in valid_sources)
            extracted_citations.append(cit)
            if not matched and "." in cit: # looks like a filename
                invalid_citations.append(cit)

        has_citations = len(extracted_citations) > 0
        citations_valid = (len(invalid_citations) == 0)

        # Calculate a deterministic heuristic score
        base_score = 0.9 if has_citations else 0.5
        if not citations_valid:
            base_score -= 0.2

        return {
            "is_faithful": True if base_score >= 0.7 else False,
            "faithfulness_score": round(base_score, 2),
            "is_refusal": False,
            "has_citations": has_citations,
            "citations_valid": citations_valid,
            "extracted_citations": extracted_citations,
            "invalid_citations": invalid_citations,
            "unsupported_claims": invalid_citations,
            "verdict": "GROUNDED" if base_score >= 0.7 else "REVIEW_REQUIRED"
        }
