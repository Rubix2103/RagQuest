import os
import json
import logging
from typing import List, Dict, Any, Optional, Tuple
import chromadb
from chromadb.config import Settings
from ingestion.chunker import Chunk
from retrieval.embeddings import EmbeddingEngine

logger = logging.getLogger(__name__)

class VectorStore:
    """
    ChromaDB-backed Vector Store implementing Parent-Child retrieval.
    Embeds small child chunks for high-granularity semantic matching,
    and returns full parent chunks to generation context.
    """
    def __init__(
        self,
        persist_dir: str = "data/chroma",
        embedding_engine: Optional[EmbeddingEngine] = None
    ):
        self.persist_dir = persist_dir
        os.makedirs(self.persist_dir, exist_ok=True)
        self.embedding_engine = embedding_engine or EmbeddingEngine()

        self.client = chromadb.PersistentClient(
            path=self.persist_dir,
            settings=Settings(anonymized_telemetry=False, allow_reset=True)
        )

        # Collection for small child chunks (with embeddings)
        self.children_collection = self.client.get_or_create_collection(
            name="child_chunks",
            metadata={"hnsw:space": "cosine"}
        )

        # Parent chunk store: file-backed JSON dictionary for instant parent resolution
        self.parent_store_path = os.path.join(self.persist_dir, "parent_chunks.json")
        self.parent_chunks: Dict[str, Dict[str, Any]] = {}
        self._load_parent_store()

    def _load_parent_store(self):
        if os.path.exists(self.parent_store_path):
            try:
                with open(self.parent_store_path, "r", encoding="utf-8") as f:
                    self.parent_chunks = json.load(f)
            except Exception as e:
                logger.error(f"Error loading parent store: {e}")
                self.parent_chunks = {}
        else:
            self.parent_chunks = {}

    def _save_parent_store(self):
        try:
            with open(self.parent_store_path, "w", encoding="utf-8") as f:
                json.dump(self.parent_chunks, f, indent=2, ensure_ascii=False)
        except Exception as e:
            logger.error(f"Error saving parent store: {e}")

    def add_chunks(self, child_chunks: List[Chunk], parent_chunks: List[Chunk]):
        """Indexes child chunks with dense embeddings, and registers parent chunks."""
        # 1. Register parents
        for p in parent_chunks:
            self.parent_chunks[p.parent_id] = p.to_dict()
        self._save_parent_store()

        if not child_chunks:
            return

        # 2. Compute embeddings for child chunks
        texts = [c.text for c in child_chunks]
        embeddings = self.embedding_engine.embed_documents(texts)

        # 3. Add to Chroma in batches of 100
        batch_size = 100
        for i in range(0, len(child_chunks), batch_size):
            b_chunks = child_chunks[i:i + batch_size]
            b_embeds = embeddings[i:i + batch_size]

            ids = [c.chunk_id for c in b_chunks]
            documents = [c.text for c in b_chunks]
            metadatas = []
            for c in b_chunks:
                # Chroma metadata values must be str, int, float, or bool
                meta = {
                    "source_filename": c.source_filename,
                    "parent_id": c.parent_id,
                    "page_number": c.page_number if c.page_number is not None else -1,
                    "sheet_name": c.sheet_name or "",
                    "section_heading": c.section_heading or "General",
                    "element_type": c.element_type,
                    "upload_timestamp": c.upload_timestamp
                }
                metadatas.append(meta)

            self.children_collection.upsert(
                ids=ids,
                documents=documents,
                embeddings=b_embeds,
                metadatas=metadatas
            )
        logger.info(f"Added {len(child_chunks)} child chunks and {len(parent_chunks)} parent chunks to VectorStore.")

    def search(
        self,
        query: str,
        top_k: int = 15,
        filter_dict: Optional[Dict[str, Any]] = None
    ) -> List[Dict[str, Any]]:
        """
        Performs dense semantic search against child chunks,
        then resolves parent chunks for context expansion.
        """
        if self.children_collection.count() == 0:
            return []

        query_embedding = self.embedding_engine.embed_query(query)

        query_args = {
            "query_embeddings": [query_embedding],
            "n_results": min(top_k, self.children_collection.count())
        }
        if filter_dict:
            query_args["where"] = filter_dict

        results = self.children_collection.query(**query_args)

        hits: List[Dict[str, Any]] = []
        if not results or not results["ids"] or not results["ids"][0]:
            return hits

        for idx in range(len(results["ids"][0])):
            cid = results["ids"][0][idx]
            child_text = results["documents"][0][idx]
            meta = results["metadatas"][0][idx]
            distance = results["distances"][0][idx] if "distances" in results and results["distances"] else 0.0
            
            # Cosine distance to similarity: similarity = 1 - distance (or max(0, 1 - distance))
            similarity_score = max(0.0, 1.0 - float(distance))

            parent_id = meta.get("parent_id")
            parent_info = self.parent_chunks.get(parent_id, {})
            parent_text = parent_info.get("text", child_text)

            hits.append({
                "chunk_id": cid,
                "parent_id": parent_id,
                "child_text": child_text,
                "parent_text": parent_text,
                "source_filename": meta.get("source_filename"),
                "page_number": meta.get("page_number") if meta.get("page_number") != -1 else None,
                "sheet_name": meta.get("sheet_name") if meta.get("sheet_name") else None,
                "section_heading": meta.get("section_heading", "General"),
                "element_type": meta.get("element_type", "text"),
                "dense_score": similarity_score,
                "score": similarity_score
            })

        return hits

    def search_batch(
        self,
        queries: List[str],
        top_k: int = 15,
        filter_dict: Optional[Dict[str, Any]] = None
    ) -> List[Dict[str, Any]]:
        """
        Batch-embeds multiple queries in a single API call and queries ChromaDB,
        dramatically reducing multi-query retrieval latency.
        """
        if not queries or self.children_collection.count() == 0:
            return []

        query_embeddings = self.embedding_engine.embed_documents(queries)
        query_args = {
            "query_embeddings": query_embeddings,
            "n_results": min(top_k, self.children_collection.count())
        }
        if filter_dict:
            query_args["where"] = filter_dict

        results = self.children_collection.query(**query_args)
        hits: List[Dict[str, Any]] = []
        if not results or not results["ids"]:
            return hits

        for q_idx in range(len(results["ids"])):
            for idx in range(len(results["ids"][q_idx])):
                cid = results["ids"][q_idx][idx]
                child_text = results["documents"][q_idx][idx]
                meta = results["metadatas"][q_idx][idx]
                distance = results["distances"][q_idx][idx] if "distances" in results and results["distances"] else 0.0
                similarity_score = max(0.0, 1.0 - float(distance))

                parent_id = meta.get("parent_id")
                parent_info = self.parent_chunks.get(parent_id, {})
                parent_text = parent_info.get("text", child_text)

                hits.append({
                    "chunk_id": cid,
                    "parent_id": parent_id,
                    "child_text": child_text,
                    "parent_text": parent_text,
                    "source_filename": meta.get("source_filename"),
                    "page_number": meta.get("page_number") if meta.get("page_number") != -1 else None,
                    "sheet_name": meta.get("sheet_name") if meta.get("sheet_name") else None,
                    "section_heading": meta.get("section_heading", "General"),
                    "element_type": meta.get("element_type", "text"),
                    "dense_score": similarity_score,
                    "score": similarity_score
                })
        return hits

    def get_parent_chunk(self, parent_id: str) -> Optional[Dict[str, Any]]:
        return self.parent_chunks.get(parent_id)

    def delete_by_source(self, filename: str) -> int:
        """Deletes all child chunks and parent chunks associated with a filename."""
        deleted_count = 0
        try:
            # Query IDs with source_filename
            existing = self.children_collection.get(where={"source_filename": filename})
            if existing and existing["ids"]:
                self.children_collection.delete(ids=existing["ids"])
                deleted_count = len(existing["ids"])

            # Delete matching parents
            pids_to_del = [pid for pid, p in self.parent_chunks.items() if p.get("source_filename") == filename]
            for pid in pids_to_del:
                del self.parent_chunks[pid]
            self._save_parent_store()

            logger.info(f"Deleted {deleted_count} children and {len(pids_to_del)} parents for {filename}")
        except Exception as e:
            logger.error(f"Error deleting chunks for {filename}: {e}")
        return deleted_count

    def clear(self):
        try:
            self.client.delete_collection("child_chunks")
        except Exception:
            pass
        self.children_collection = self.client.get_or_create_collection(
            name="child_chunks",
            metadata={"hnsw:space": "cosine"}
        )
        self.parent_chunks = {}
        self._save_parent_store()
