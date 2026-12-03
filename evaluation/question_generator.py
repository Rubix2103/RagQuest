import os
import re
import json
import logging
from typing import List, Dict, Any, Optional
from ingestion.parsers import DocumentParser
from generation.llm import GeminiLLMClient

logger = logging.getLogger(__name__)

CATEGORIES = [
    "Direct factual",
    "Semantic paraphrasing",
    "Numerical",
    "Multi-hop",
    "Multi-part",
    "Conditional",
    "Table",
    "Comparison",
    "Missing-information abstention",
    "Adversarial"
]


def _extract_doc_text(filepath: str) -> str:
    with open(filepath, "rb") as f:
        data = f.read()
    elements = DocumentParser.parse(data, os.path.basename(filepath))
    return "\n\n".join(
        f"[Page {e.page_number or 1} | {e.section_heading}]\n{e.text}"
        for e in elements if e.text.strip()
    )


def generate_and_validate_questions(
    documents: List[Dict[str, Any]],
    output_path: str,
    questions_per_doc: int = 8,
    seed: int = 42,
    force_regen: bool = False
) -> List[Dict[str, Any]]:
    """
    Generates diverse evaluation questions from documents and performs an
    independent 2nd-pass verification against the raw document text.
    """
    if os.path.exists(output_path) and not force_regen:
        with open(output_path, "r", encoding="utf-8") as f:
            cached = json.load(f)
        logger.info(f"Loaded {len(cached)} cached validated questions from {output_path}")
        return cached

    llm = GeminiLLMClient(model_name="gemini-3.5-flash-lite", temperature=0.1)
    validator_llm = GeminiLLMClient(model_name="gemini-3.5-flash-lite", temperature=0.0)
    all_questions: List[Dict[str, Any]] = []

    for doc in documents:
        doc_id = doc["doc_id"]
        fname = doc["filename"]
        fpath = doc["path"]
        domain = doc.get("domain", "General")
        fmt = doc.get("format", "TXT")
        size_bytes = doc.get("size_bytes", 0)

        raw_text = _extract_doc_text(fpath)
        if not raw_text.strip():
            logger.warning(f"Skipping empty parsed text for {fname}")
            continue

        # Sample beginning, middle, and end if document is very long (>14k chars)
        if len(raw_text) > 14000:
            excerpt = (
                raw_text[:5500]
                + "\n\n[...MIDDLE SECTION...]\n\n"
                + raw_text[len(raw_text)//2 - 2000 : len(raw_text)//2 + 2500]
                + "\n\n[...END SECTION...]\n\n"
                + raw_text[-4000:]
            )
        else:
            excerpt = raw_text

        gen_prompt = f"""You are an independent QA benchmark designer.
Given the following document excerpt from "{fname}" (Domain: {domain}, Format: {fmt}), generate {questions_per_doc} high-quality evaluation questions covering diverse categories:
- Direct factual (exact single-passage lookup)
- Semantic paraphrasing (ask using synonyms/different wording than the text)
- Numerical (exact values, percentages, dates, thresholds, limits)
- Multi-hop or Multi-part (combining 2-4 facts across sections)
- Conditional / Table / Comparison (if/then exceptions, table rows, comparisons)
- Missing-information abstention (1 question about a plausible topic genuinely NOT in the document; set should_abstain=true)
- Adversarial (1 question with a false numerical premise or nonexistent rule; set should_abstain=true or expect correction)

For EACH question, provide a JSON object with:
- "question": string
- "category": one of {CATEGORIES}
- "expected_answer": concise ground-truth answer (or "ABSTAIN - not in document" if should_abstain=true)
- "evidence_phrases": list of 1-3 EXACT verbatim short phrases (3-8 words each) copied from the document that prove the answer (empty list [] if should_abstain=true)
- "expected_location": page or section name from the excerpt
- "should_abstain": boolean
- "difficulty": "easy" | "medium" | "hard"

Return ONLY a valid JSON array. No markdown fences.

Document Excerpt:
{excerpt}"""

        try:
            raw_resp = llm.generate(prompt=gen_prompt, temperature=0.1)
            cleaned = re.sub(r"^```json\s*", "", raw_resp.strip())
            cleaned = re.sub(r"\s*```$", "", cleaned).strip()
            candidates = json.loads(cleaned)
            if not isinstance(candidates, list):
                continue
        except Exception as e:
            logger.warning(f"Question generation failed for {fname}: {e}")
            continue

        # Independent Pass 2: Deterministic + LLM evidence verification
        raw_lower = raw_text.lower()
        doc_len_bucket = "short" if size_bytes < 15000 else ("medium" if size_bytes < 120000 else "long")

        for q_idx, item in enumerate(candidates):
            if not isinstance(item, dict) or not item.get("question"):
                continue
            should_abstain = bool(item.get("should_abstain", False))
            phrases = [str(p).strip() for p in item.get("evidence_phrases", []) if str(p).strip()]

            if not should_abstain:
                # Verify at least 1 verbatim evidence phrase exists in the actual full parsed document
                verified_phrases = [p for p in phrases if p.lower() in raw_lower]
                if not verified_phrases:
                    # Fallback: check 3+ word sub-spans or skip unverified question
                    continue
                phrases = verified_phrases
            else:
                # Independent check: confirm the abstention question is NOT answered in raw_text
                val_prompt = (
                    f"Does the following document contain the answer to this question? "
                    f"Reply strictly YES or NO.\nQuestion: {item['question']}\nDocument:\n{excerpt[:6000]}"
                )
                verdict = validator_llm.generate(prompt=val_prompt, temperature=0.0).strip().upper()
                if verdict.startswith("YES"):
                    continue  # Discard false abstention

            all_questions.append({
                "question_id": f"{doc_id}_q{q_idx + 1}",
                "doc_id": doc_id,
                "filename": fname,
                "domain": domain,
                "format": fmt,
                "doc_length": doc_len_bucket,
                "source_type": doc.get("source_type", "unknown"),
                "question": item["question"].strip(),
                "category": item.get("category", "Direct factual"),
                "expected_answer": item.get("expected_answer", ""),
                "evidence_phrases": phrases,
                "expected_location": item.get("expected_location", ""),
                "should_abstain": should_abstain,
                "difficulty": item.get("difficulty", "medium")
            })

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(all_questions, f, indent=2, ensure_ascii=False)

    logger.info(f"Generated and validated {len(all_questions)} questions -> {output_path}")
    return all_questions
