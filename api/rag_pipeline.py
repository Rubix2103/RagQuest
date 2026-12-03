import os
import re
import time
import json
import logging
from datetime import datetime
from typing import List, Dict, Any, Generator, Tuple, Optional

from api.config import settings
from ingestion import DocumentParser, ParentChildChunker, DocumentRegistry
from retrieval import (
    EmbeddingEngine,
    VectorStore,
    BM25SearchEngine,
    HybridFusion,
    QueryTransformer,
    CrossEncoderReranker,
    QueryDecomposer
)
from retrieval.bm25_search import _STOPWORDS
from generation import (
    GeminiLLMClient,
    STRICT_RAG_SYSTEM_PROMPT,
    USER_RAG_PROMPT_TEMPLATE,
    GuardrailsManager
)
from evaluation import RAGEvaluator

logger = logging.getLogger(__name__)


class AdvancedRAGPipeline:
    """
    Production-Grade Advanced RAG Pipeline:
    Ingestion -> Structure-Aware Parent-Child Chunking -> Dual Index (Chroma + BM25)
    Query Contextualization -> Query Decomposition -> Per-Subquery Hybrid Search (RRF)
    Cross-Encoder Reranking -> Bounded Iterative Retrieval Repair -> Coverage Tracking
    Diversity-Aware Context Construction -> Strict Grounded Generation -> Faithfulness Audit
    """
    def __init__(self):
        self.registry = DocumentRegistry(data_dir=settings.DATA_DIR)
        self.chunker = ParentChildChunker(
            parent_chunk_size=settings.PARENT_CHUNK_SIZE,
            child_chunk_size=settings.CHILD_CHUNK_SIZE
        )
        self.embedding_engine = EmbeddingEngine(
            api_key=settings.GEMINI_API_KEY,
            model_name=settings.EMBEDDING_MODEL
        )
        self.vector_store = VectorStore(
            persist_dir=settings.CHROMA_DIR,
            embedding_engine=self.embedding_engine
        )
        self.bm25_engine = BM25SearchEngine(persist_dir=settings.BM25_DIR)
        self.hybrid_fusion = HybridFusion(rrf_k=60)
        self.query_transformer = QueryTransformer(
            api_key=settings.GEMINI_API_KEY,
            model_name="gemini-3.5-flash-lite"
        )
        self.reranker = CrossEncoderReranker(model_name=settings.RERANKER_MODEL)
        self.llm = GeminiLLMClient(
            api_key=settings.GEMINI_API_KEY,
            model_name=settings.LLM_MODEL,
            temperature=0.1
        )
        self.decomposer = QueryDecomposer(
            llm_client=GeminiLLMClient(
                api_key=settings.GEMINI_API_KEY,
                model_name="gemini-3.5-flash-lite",
                temperature=0.0
            )
        )
        self.guardrails = GuardrailsManager(llm_client=self.llm)

    def ingest_file(self, file_bytes: bytes, filename: str) -> Dict[str, Any]:
        """Parses, chunks, embeds, and indexes an uploaded document."""
        if not file_bytes:
            raise ValueError(f"File '{filename}' is empty.")

        if self.registry.get_document(filename):
            self.delete_document(filename)

        ts = datetime.utcnow().isoformat()
        elements = DocumentParser.parse(file_bytes, filename)
        if not elements:
            raise ValueError(f"No readable content extracted from '{filename}'.")

        parent_chunks, child_chunks = self.chunker.chunk_elements(
            elements=elements,
            source_filename=filename,
            upload_timestamp=ts
        )

        self.vector_store.add_chunks(child_chunks=child_chunks, parent_chunks=parent_chunks)
        self.bm25_engine.add_chunks(child_chunks)

        ext = os.path.splitext(filename)[1].lower().lstrip(".") or "txt"
        pages = {e.page_number for e in elements if e.page_number is not None}
        sheets = {e.sheet_name for e in elements if e.sheet_name is not None}

        doc_meta = {
            "filename": filename,
            "file_type": ext.upper(),
            "file_size_bytes": len(file_bytes),
            "num_pages": len(pages) if pages else (len(sheets) if sheets else 1),
            "num_parent_chunks": len(parent_chunks),
            "num_child_chunks": len(child_chunks),
            "upload_timestamp": ts
        }
        self.registry.add_document(filename, doc_meta)
        return doc_meta

    def delete_document(self, filename: str) -> bool:
        """Cleanly removes a document from Vector Store, BM25, and Registry."""
        self.vector_store.delete_by_source(filename)
        self.bm25_engine.delete_by_source(filename)
        return self.registry.remove_document(filename)

    def list_documents(self) -> List[Dict[str, Any]]:
        return self.registry.list_documents()

    def clear_all(self):
        self.vector_store.clear()
        self.bm25_engine.clear()
        self.registry.clear()

    def ingest_directory(self, dir_path: str) -> Dict[str, Any]:
        """Recursively ingests all supported files in a directory."""
        supported_exts = {
            ".pdf", ".docx", ".doc", ".xlsx", ".xls", ".csv",
            ".md", ".markdown", ".html", ".htm", ".json", ".jsonl",
            ".log", ".db", ".sqlite", ".sqlite3", ".txt", ".yaml", ".yml"
        }
        indexed = []
        errors = []
        for root, dirs, files in os.walk(dir_path):
            dirs[:] = [d for d in dirs if not d.startswith(".")]
            for fname in sorted(files):
                if fname.startswith("."):
                    continue
                ext = os.path.splitext(fname)[1].lower()
                if ext not in supported_exts:
                    continue
                fpath = os.path.join(root, fname)
                try:
                    with open(fpath, "rb") as f:
                        data = f.read()
                    if data:
                        meta = self.ingest_file(data, fname)
                        indexed.append(meta)
                except Exception as e:
                    errors.append({"filename": fname, "error": str(e)})
        return {"indexed": indexed, "errors": errors}

    # ==================== EVIDENCE & COVERAGE HELPERS ====================

    @staticmethod
    def _extract_key_terms(query: str) -> List[str]:
        tokens = re.findall(r"\$?[0-9]+(?:\.[0-9]+)?%?|[a-zA-Z0-9_\-]+", query.lower())
        return [t for t in tokens if t not in _STOPWORDS and len(t) > 1]

    def _assess_subquery_evidence(self, subquery: str, chunks: List[Dict[str, Any]]) -> Tuple[str, float]:
        """
        Determines whether retrieved chunks contain sufficient evidence for a subquery.
        Returns (status, confidence) where status in {'YES', 'PARTIAL', 'NO'}.
        """
        if not chunks:
            return "NO", 0.0

        key_terms = self._extract_key_terms(subquery)
        top_chunk = chunks[0]
        top_rerank = float(top_chunk.get("rerank_score", 0.0))
        top_score = float(top_chunk.get("score", 0.0))

        # Check lexical & numerical coverage across top 3 parent chunks
        combined_text = " ".join(
            (c.get("parent_text") or c.get("child_text") or "").lower()
            for c in chunks[:3]
        )
        matched_terms = [t for t in key_terms if t in combined_text]
        term_ratio = len(matched_terms) / max(1, len(key_terms))

        # Check numerical/duration match if query asks for numbers, durations, or thresholds
        q_nums = re.findall(r"\$?[0-9]+(?:\.[0-9]+)?%?", subquery.lower())
        asks_duration_or_amount = bool(re.search(
            r"\b(how long|duration|remain active|expire|expiry|deadline|within|how many|threshold|amount|cost|fee|salary|entitlement)\b",
            subquery.lower()
        ))
        has_time_or_money = bool(re.search(r"\b(\d+|one|two|three|six|seven|ten|twelve|eighteen|twenty)\s*(days?|working days?|months?|years?|weeks?|hours?)\b|\$\d+", combined_text))

        num_penalty = 0.0
        if q_nums and not any(n.lstrip("$") in combined_text for n in q_nums):
            num_penalty = 0.20
        elif asks_duration_or_amount and not has_time_or_money:
            return "NO", round(max(0.0, top_rerank - 0.2), 3)

        confidence = min(1.0, max(top_rerank, term_ratio * 0.85, top_score) - num_penalty)

        if (top_rerank >= 0.20 and term_ratio >= 0.4) or term_ratio >= 0.65:
            return "YES", round(confidence, 3)
        elif term_ratio >= 0.40 or top_rerank >= 0.08:
            return "PARTIAL", round(confidence, 3)
        return "NO", round(confidence, 3)

    def _retrieve_for_queries(
        self,
        queries: List[str],
        rerank_query: str,
        pool_size: int,
        top_k: int,
        use_dense: bool,
        use_hybrid: bool,
        use_reranker: bool
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        """Executes dense/sparse/hybrid retrieval + RRF + reranking for a query set and returns candidates + stats."""
        t_ret0 = time.time()
        all_dense_hits = self.vector_store.search_batch(queries, top_k=pool_size) if use_dense else []
        all_bm25_hits: List[Dict[str, Any]] = []

        if use_hybrid or not use_dense:
            for q in queries:
                all_bm25_hits.extend(self.bm25_engine.search(q, top_k=pool_size))

        for b_hit in all_bm25_hits:
            if not b_hit.get("parent_text"):
                p_info = self.vector_store.get_parent_chunk(b_hit["parent_id"])
                b_hit["parent_text"] = p_info.get("text", b_hit["child_text"]) if p_info else b_hit["child_text"]

        dedup_dense: Dict[str, Dict[str, Any]] = {}
        for h in all_dense_hits:
            cid = h["chunk_id"]
            if cid not in dedup_dense or h["dense_score"] > dedup_dense[cid]["dense_score"]:
                dedup_dense[cid] = h
        dense_list = sorted(dedup_dense.values(), key=lambda x: x["dense_score"], reverse=True)

        dedup_bm25: Dict[str, Dict[str, Any]] = {}
        for h in all_bm25_hits:
            cid = h["chunk_id"]
            if cid not in dedup_bm25 or h["bm25_score"] > dedup_bm25[cid]["bm25_score"]:
                dedup_bm25[cid] = h
        bm25_list = sorted(dedup_bm25.values(), key=lambda x: x["bm25_score"], reverse=True)

        if use_dense and (use_hybrid or not use_dense) and bm25_list and dense_list:
            candidates = self.hybrid_fusion.fuse(dense_list, bm25_list, top_n=max(20, pool_size))
        elif not use_dense and bm25_list:
            candidates = bm25_list[:max(20, pool_size)]
        else:
            candidates = dense_list[:max(20, pool_size)]

        retrieval_ms = round((time.time() - t_ret0) * 1000, 1)

        t_rer0 = time.time()
        if use_reranker and candidates:
            reranked = self.reranker.rerank(rerank_query, candidates, top_k=top_k * 2)
        else:
            reranked = candidates[:top_k * 2]
        rerank_ms = round((time.time() - t_rer0) * 1000, 1)

        # Deduplicate by parent_id
        unique_parents: List[Dict[str, Any]] = []
        seen_pids = set()
        for c in reranked:
            pid = c.get("parent_id")
            if pid and pid in seen_pids:
                continue
            if pid:
                seen_pids.add(pid)
            unique_parents.append(c)

        stats = {
            "dense_count": len(dense_list),
            "bm25_count": len(bm25_list),
            "fused_count": len(candidates),
            "reranked_count": len(unique_parents),
            "retrieval_ms": retrieval_ms,
            "rerank_ms": rerank_ms
        }
        return unique_parents, stats

    def retrieve_advanced(
        self,
        query: str,
        chat_history: Optional[List[Dict[str, str]]] = None,
        top_k: int = 5,
        use_dense: bool = True,
        use_hybrid: bool = True,
        use_reranker: bool = True,
        use_multi_query: bool = False,
        use_hyde: bool = False,
        enable_decomposition: bool = True,
        max_repair_attempts: int = 2
    ) -> Dict[str, Any]:
        """
        Full decomposed, hybrid, repair-capable retrieval with coverage tracking
        and diversity-aware context construction.
        """
        t_start = time.time()
        chat_history = chat_history or []

        # 1. Conversational Contextualization
        standalone_query = self.query_transformer.contextualize_query(query, chat_history)

        # 2. Query Decomposition
        t_dec0 = time.time()
        if enable_decomposition:
            subqueries = self.decomposer.decompose(standalone_query)
        else:
            subqueries = [standalone_query]
        decomposition_ms = round((time.time() - t_dec0) * 1000, 1)

        per_subquery_results: Dict[str, List[Dict[str, Any]]] = {}
        coverage_state: List[Dict[str, Any]] = []
        total_retrieval_ms = 0.0
        total_rerank_ms = 0.0
        all_candidates_debug: List[Dict[str, Any]] = []

        # 3. Initial Batch Dense Search across all subqueries (1 API call for all subqueries!)
        pool_size = max(15, top_k * 3)
        for sq in subqueries:
            queries_for_sq = [sq]
            if use_multi_query and len(subqueries) == 1:
                queries_for_sq = self.query_transformer.expand_multi_queries(sq, n=2)
            if use_hyde:
                hyde_doc = self.query_transformer.generate_hyde(sq)
                if hyde_doc:
                    queries_for_sq.append(hyde_doc)

            chunks, stats = self._retrieve_for_queries(
                queries=queries_for_sq,
                rerank_query=sq,
                pool_size=pool_size,
                top_k=top_k,
                use_dense=use_dense,
                use_hybrid=use_hybrid,
                use_reranker=use_reranker
            )
            total_retrieval_ms += stats["retrieval_ms"]
            total_rerank_ms += stats["rerank_ms"]

            status, conf = self._assess_subquery_evidence(sq, chunks)
            repair_attempts_used = 0
            repair_queries_tried: List[str] = []

            # 4. Bounded Iterative Retrieval Repair for weak/missing subqueries
            while (status == "NO" or (status == "PARTIAL" and conf < 0.50)) and repair_attempts_used < max_repair_attempts:
                repair_attempts_used += 1
                rep_queries = self.decomposer.generate_repair_queries(sq, attempt=repair_attempts_used)
                repair_queries_tried.extend(rep_queries)

                rep_chunks, rep_stats = self._retrieve_for_queries(
                    queries=rep_queries,
                    rerank_query=sq,
                    pool_size=pool_size + 15,
                    top_k=top_k,
                    use_dense=use_dense,
                    use_hybrid=True,  # Force hybrid during repair to catch exact keywords
                    use_reranker=use_reranker
                )
                total_retrieval_ms += rep_stats["retrieval_ms"]
                total_rerank_ms += rep_stats["rerank_ms"]

                # Merge new unique parent chunks
                existing_pids = {c.get("parent_id") for c in chunks}
                for rc in rep_chunks:
                    if rc.get("parent_id") not in existing_pids:
                        chunks.append(rc)
                        existing_pids.add(rc.get("parent_id"))

                chunks.sort(key=lambda x: x.get("score", 0.0), reverse=True)
                status, conf = self._assess_subquery_evidence(sq, chunks)

            per_subquery_results[sq] = chunks
            coverage_state.append({
                "subquery": sq,
                "evidence_found": status,
                "confidence": conf,
                "repair_attempts": repair_attempts_used,
                "repair_queries": repair_queries_tried,
                "candidates_count": len(chunks)
            })

            for c in chunks[:5]:
                all_candidates_debug.append({
                    "subquery": sq,
                    "chunk_id": c.get("chunk_id"),
                    "parent_id": c.get("parent_id"),
                    "source_filename": c.get("source_filename"),
                    "page_number": c.get("page_number"),
                    "section_heading": c.get("section_heading"),
                    "dense_score": round(float(c.get("dense_score", 0.0)), 4),
                    "bm25_score": round(float(c.get("bm25_score", 0.0)), 4),
                    "rrf_score": round(float(c.get("rrf_score", 0.0)), 4),
                    "rerank_score": round(float(c.get("rerank_score", 0.0)), 4),
                    "final_score": round(float(c.get("score", 0.0)), 4),
                    "included_in_context": False
                })

        # 5. Diversity-Aware Context Construction (Round-robin across subqueries + per-file cap)
        context_budget = max(top_k, min(18, len(subqueries) * 2)) if len(subqueries) > 1 else top_k
        final_chunks: List[Dict[str, Any]] = []
        seen_parent_ids = set()
        file_counts: Dict[str, int] = {}
        max_per_file = max(3, context_budget // 3)

        max_depth = max((len(v) for v in per_subquery_results.values()), default=0)
        # Pass 1: Cross-source diversity (cap per source_filename so one large log/DB doesn't crowd out other sources)
        for depth in range(max_depth):
            if len(final_chunks) >= context_budget:
                break
            for sq in subqueries:
                if len(final_chunks) >= context_budget:
                    break
                sq_chunks = per_subquery_results.get(sq, [])
                if depth < len(sq_chunks):
                    cand = sq_chunks[depth]
                    pid = cand.get("parent_id")
                    fname = cand.get("source_filename", "")
                    if (pid and pid in seen_parent_ids) or file_counts.get(fname, 0) >= max_per_file:
                        continue
                    if pid:
                        seen_parent_ids.add(pid)
                    file_counts[fname] = file_counts.get(fname, 0) + 1
                    cand_copy = dict(cand)
                    cand_copy["matched_subquery"] = sq
                    final_chunks.append(cand_copy)

        # Pass 2: Fill any remaining budget without file cap
        if len(final_chunks) < context_budget:
            for depth in range(max_depth):
                if len(final_chunks) >= context_budget:
                    break
                for sq in subqueries:
                    if len(final_chunks) >= context_budget:
                        break
                    sq_chunks = per_subquery_results.get(sq, [])
                    if depth < len(sq_chunks):
                        cand = sq_chunks[depth]
                        pid = cand.get("parent_id")
                        if pid and pid in seen_parent_ids:
                            continue
                        if pid:
                            seen_parent_ids.add(pid)
                        cand_copy = dict(cand)
                        cand_copy["matched_subquery"] = sq
                        final_chunks.append(cand_copy)

        included_pids = {c.get("parent_id") for c in final_chunks}
        for dbg in all_candidates_debug:
            if dbg["parent_id"] in included_pids:
                dbg["included_in_context"] = True

        # Determine overall abstention category
        yes_count = sum(1 for s in coverage_state if s["evidence_found"] == "YES")
        partial_count = sum(1 for s in coverage_state if s["evidence_found"] == "PARTIAL")
        if yes_count == len(coverage_state) and yes_count > 0:
            abstention_status = "EXPLICITLY_STATED"
        elif yes_count > 0 or partial_count > 0:
            abstention_status = "PARTIALLY_STATED"
        else:
            abstention_status = "NOT_FOUND_AFTER_RETRIEVAL"

        total_ms = round((time.time() - t_start) * 1000, 1)

        return {
            "standalone_query": standalone_query,
            "subqueries": subqueries,
            "chunks": final_chunks,
            "coverage_state": coverage_state,
            "abstention_status": abstention_status,
            "debug_trace": {
                "original_query": query,
                "standalone_query": standalone_query,
                "decomposed_subqueries": subqueries,
                "coverage_state": coverage_state,
                "abstention_status": abstention_status,
                "chunks_sent_to_llm": len(final_chunks),
                "candidates": all_candidates_debug,
                "latencies_ms": {
                    "decomposition_ms": decomposition_ms,
                    "retrieval_ms": round(total_retrieval_ms, 1),
                    "rerank_ms": round(total_rerank_ms, 1),
                    "total_retrieval_pipeline_ms": total_ms
                }
            }
        }

    def retrieve(
        self,
        query: str,
        chat_history: Optional[List[Dict[str, str]]] = None,
        top_k: int = 5,
        use_hybrid: bool = True,
        use_reranker: bool = True,
        use_multi_query: bool = False
    ) -> Tuple[str, List[Dict[str, Any]]]:
        """Backward-compatible wrapper around retrieve_advanced."""
        res = self.retrieve_advanced(
            query=query,
            chat_history=chat_history,
            top_k=top_k,
            use_hybrid=use_hybrid,
            use_reranker=use_reranker,
            use_multi_query=use_multi_query,
            enable_decomposition=settings.ENABLE_QUERY_DECOMPOSITION,
            max_repair_attempts=settings.MAX_REPAIR_ATTEMPTS
        )
        return res["standalone_query"], res["chunks"]

    def _format_history(self, chat_history: List[Dict[str, str]]) -> str:
        if not chat_history:
            return "None"
        lines = []
        for m in chat_history[-4:]:
            role = m.get("role", "user").upper()
            content = m.get("content", "")[:400]
            lines.append(f"{role}: {content}")
        return "\n".join(lines)

    @staticmethod
    def _format_coverage_plan(coverage_state: List[Dict[str, Any]]) -> str:
        lines = []
        for idx, item in enumerate(coverage_state, 1):
            lines.append(
                f"{idx}. Subquestion: {item['subquery']} | Retrieval Evidence: {item['evidence_found']}"
            )
        return "\n".join(lines) if lines else "Single query"

    def answer_query(
        self,
        query: str,
        chat_history: Optional[List[Dict[str, str]]] = None,
        top_k: int = 5,
        use_dense: bool = True,
        use_hybrid: bool = True,
        use_reranker: bool = True,
        use_multi_query: bool = False,
        use_hyde: bool = False,
        enable_decomposition: Optional[bool] = None,
        max_repair_attempts: Optional[int] = None,
        debug: bool = False
    ) -> Dict[str, Any]:
        """Non-streaming end-to-end RAG execution with coverage tracking and optional debug trace."""
        t0 = time.time()
        chat_history = chat_history or []
        use_decomp = settings.ENABLE_QUERY_DECOMPOSITION if enable_decomposition is None else enable_decomposition
        rep_limit = settings.MAX_REPAIR_ATTEMPTS if max_repair_attempts is None else max_repair_attempts

        if not self.list_documents():
            return {
                "answer": "I cannot find the answer to this in the provided documents. No documents have been uploaded yet.",
                "standalone_query": query,
                "sources": [],
                "guardrails": {"is_relevant": False, "is_faithful": True, "verdict": "NO_DOCS"},
                "evaluation": {"grounding_status": "PASS", "is_refusal": True}
            }

        ret = self.retrieve_advanced(
            query=query,
            chat_history=chat_history,
            top_k=top_k,
            use_dense=use_dense,
            use_hybrid=use_hybrid,
            use_reranker=use_reranker,
            use_multi_query=use_multi_query,
            use_hyde=use_hyde,
            enable_decomposition=use_decomp,
            max_repair_attempts=rep_limit
        )

        standalone_query = ret["standalone_query"]
        retrieved_chunks = ret["chunks"]
        coverage_state = ret["coverage_state"]

        if not retrieved_chunks:
            refusal_msg = "I cannot find the answer to this in the provided documents."
            out = {
                "answer": refusal_msg,
                "standalone_query": standalone_query,
                "sources": [],
                "coverage_state": coverage_state,
                "abstention_status": "NOT_FOUND_AFTER_RETRIEVAL",
                "guardrails": {
                    "is_relevant": False,
                    "relevance_reason": "No chunks retrieved after repair",
                    "is_faithful": True,
                    "verdict": "GROUNDED_REFUSAL"
                },
                "evaluation": {"grounding_status": "PASS", "is_refusal": True}
            }
            if debug or settings.DEBUG_RETRIEVAL:
                out["debug_trace"] = ret["debug_trace"]
            return out

        context_str = self.guardrails.format_context_blocks(retrieved_chunks)
        coverage_plan = self._format_coverage_plan(coverage_state)
        history_str = self._format_history(chat_history)

        prompt = USER_RAG_PROMPT_TEMPLATE.format(
            context_blocks=context_str,
            coverage_plan=coverage_plan,
            conversation_history=history_str,
            user_question=standalone_query
        )

        t_gen0 = time.time()
        answer = self.llm.generate(
            prompt=prompt,
            system_instruction=STRICT_RAG_SYSTEM_PROMPT,
            temperature=0.1
        )
        gen_ms = round((time.time() - t_gen0) * 1000, 1)

        faithfulness = self.guardrails.verify_faithfulness(
            question=standalone_query,
            context_str=context_str,
            answer=answer,
            retrieved_chunks=retrieved_chunks
        )
        eval_metrics = RAGEvaluator.evaluate(standalone_query, answer, retrieved_chunks, faithfulness)

        ret["debug_trace"]["latencies_ms"]["generation_ms"] = gen_ms
        ret["debug_trace"]["latencies_ms"]["total_ms"] = round((time.time() - t0) * 1000, 1)

        out = {
            "answer": answer,
            "standalone_query": standalone_query,
            "sources": retrieved_chunks,
            "coverage_state": coverage_state,
            "abstention_status": ret["abstention_status"],
            "guardrails": faithfulness,
            "evaluation": eval_metrics
        }
        if debug or settings.DEBUG_RETRIEVAL:
            out["debug_trace"] = ret["debug_trace"]
        return out

    def answer_query_stream(
        self,
        query: str,
        chat_history: Optional[List[Dict[str, str]]] = None,
        top_k: int = 5,
        use_hybrid: bool = True,
        use_reranker: bool = True,
        use_multi_query: bool = False,
        enable_decomposition: Optional[bool] = None,
        debug: bool = False
    ) -> Generator[str, None, None]:
        """
        Server-Sent Events (SSE) / NDJSON streaming generator.
        Yields JSON lines with types: 'metadata', 'token', 'done'.
        """
        t0 = time.time()
        chat_history = chat_history or []
        use_decomp = settings.ENABLE_QUERY_DECOMPOSITION if enable_decomposition is None else enable_decomposition

        if not self.list_documents():
            yield json.dumps({
                "type": "metadata",
                "standalone_query": query,
                "sources": []
            }) + "\n"
            yield json.dumps({
                "type": "token",
                "content": "I cannot find the answer to this in the provided documents. Please upload one or more documents first."
            }) + "\n"
            yield json.dumps({
                "type": "done",
                "guardrails": {"is_faithful": True, "verdict": "NO_DOCS"},
                "evaluation": {"grounding_status": "PASS", "is_refusal": True}
            }) + "\n"
            return

        ret = self.retrieve_advanced(
            query=query,
            chat_history=chat_history,
            top_k=top_k,
            use_hybrid=use_hybrid,
            use_reranker=use_reranker,
            use_multi_query=use_multi_query,
            enable_decomposition=use_decomp,
            max_repair_attempts=settings.MAX_REPAIR_ATTEMPTS
        )

        standalone_query = ret["standalone_query"]
        retrieved_chunks = ret["chunks"]
        coverage_state = ret["coverage_state"]

        meta_payload: Dict[str, Any] = {
            "type": "metadata",
            "standalone_query": standalone_query,
            "subqueries": ret["subqueries"],
            "coverage_state": coverage_state,
            "sources": retrieved_chunks
        }
        if debug or settings.DEBUG_RETRIEVAL:
            meta_payload["debug_trace"] = ret["debug_trace"]

        yield json.dumps(meta_payload) + "\n"

        if not retrieved_chunks:
            refusal_msg = "I cannot find the answer to this in the provided documents."
            yield json.dumps({"type": "token", "content": refusal_msg}) + "\n"
            yield json.dumps({
                "type": "done",
                "guardrails": {
                    "is_relevant": False,
                    "relevance_reason": "No chunks retrieved after repair",
                    "is_faithful": True,
                    "verdict": "GROUNDED_REFUSAL"
                },
                "evaluation": {"grounding_status": "PASS", "is_refusal": True}
            }) + "\n"
            return

        context_str = self.guardrails.format_context_blocks(retrieved_chunks)
        coverage_plan = self._format_coverage_plan(coverage_state)
        history_str = self._format_history(chat_history)

        prompt = USER_RAG_PROMPT_TEMPLATE.format(
            context_blocks=context_str,
            coverage_plan=coverage_plan,
            conversation_history=history_str,
            user_question=standalone_query
        )

        t_gen0 = time.time()
        full_answer = ""
        for token in self.llm.generate_stream(
            prompt=prompt,
            system_instruction=STRICT_RAG_SYSTEM_PROMPT,
            temperature=0.1
        ):
            full_answer += token
            yield json.dumps({"type": "token", "content": token}) + "\n"

        gen_ms = round((time.time() - t_gen0) * 1000, 1)
        faithfulness = self.guardrails.verify_faithfulness(
            question=standalone_query,
            context_str=context_str,
            answer=full_answer,
            retrieved_chunks=retrieved_chunks
        )
        eval_metrics = RAGEvaluator.evaluate(standalone_query, full_answer, retrieved_chunks, faithfulness)

        ret["debug_trace"]["latencies_ms"]["generation_ms"] = gen_ms
        ret["debug_trace"]["latencies_ms"]["total_ms"] = round((time.time() - t0) * 1000, 1)

        done_payload: Dict[str, Any] = {
            "type": "done",
            "guardrails": faithfulness,
            "evaluation": eval_metrics
        }
        if debug or settings.DEBUG_RETRIEVAL:
            done_payload["debug_trace"] = ret["debug_trace"]

        yield json.dumps(done_payload) + "\n"
