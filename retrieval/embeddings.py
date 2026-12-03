import os
import time
import logging
from typing import List, Optional
import numpy as np

logger = logging.getLogger(__name__)

class EmbeddingEngine:
    """
    Handles dense vector embeddings.
    Uses Google Gemini embedding API (gemini-embedding-001, 3072 dims) with
    exponential-backoff retries and dimension-consistent fallback.
    """
    def __init__(self, api_key: Optional[str] = None, model_name: str = "gemini-embedding-001"):
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        self.model_name = model_name
        self.client = None
        self.onnx_ef = None
        self.quota_exhausted = False
        self.dim = 3072 if "gemini" in model_name.lower() else 384
        self._init_client()

    def _init_client(self):
        if self.model_name.lower() in ("local-minilm", "onnx-minilm", "all-minilm-l6-v2"):
            try:
                from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2
                self.onnx_ef = ONNXMiniLM_L6_V2()
                self.dim = 384
                logger.info("Initialized local ONNXMiniLM_L6_V2 embedding engine (384-dim).")
                return
            except Exception as e:
                logger.warning(f"Failed to load ONNXMiniLM_L6_V2: {e}")

        if self.api_key:
            try:
                from google import genai
                self.client = genai.Client(api_key=self.api_key)
                logger.info(f"Initialized Gemini Embedding client with model: {self.model_name}")
            except Exception as e:
                logger.warning(f"Failed to initialize Gemini GenAI client: {e}. Will use fallback.")
                self.client = None
        else:
            logger.info("No Gemini API key found. Using fallback embeddings.")
            self.dim = 384

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        if not texts:
            return []

        if self.onnx_ef is not None:
            vecs = self.onnx_ef(texts)
            return [list(map(float, v)) for v in vecs]

        if self.client:
            batch_size = 32
            all_embeddings: List[List[float]] = []
            try:
                for i in range(0, len(texts), batch_size):
                    batch = texts[i:i + batch_size]
                    res = self._call_with_retry(batch)
                    for emb in res.embeddings:
                        vals = list(emb.values)
                        self.dim = len(vals)
                        all_embeddings.append(vals)
                return all_embeddings
            except Exception as e:
                logger.error(f"Gemini embed_documents error after retries: {e}. Falling back to local embeddings.")

        return self._local_fallback_embed(texts)

    def embed_query(self, query: str) -> List[float]:
        if self.onnx_ef is not None:
            vecs = self.onnx_ef([query])
            return list(map(float, vecs[0]))

        if self.client:
            try:
                res = self._call_with_retry([query])
                vals = list(res.embeddings[0].values)
                self.dim = len(vals)
                return vals
            except Exception as e:
                logger.error(f"Gemini embed_query error after retries: {e}. Falling back to local embeddings.")

        return self._local_fallback_embed([query])[0]

    def _call_with_retry(self, contents: List[str], max_retries: int = 3):
        if self.quota_exhausted:
            raise RuntimeError("Embedding API daily quota exhausted; using local fallback.")
        for attempt in range(max_retries):
            try:
                return self.client.models.embed_content(
                    model=self.model_name,
                    contents=contents
                )
            except Exception as e:
                err_str = str(e)
                if "429" in err_str or "RESOURCE_EXHAUSTED" in err_str:
                    self.quota_exhausted = True
                    raise e
                if attempt < max_retries - 1:
                    wait_sec = 1.0 * (attempt + 1)
                    logger.warning(f"Embedding API transient error (attempt {attempt+1}/{max_retries}): {e}. Retrying in {wait_sec}s...")
                    time.sleep(wait_sec)
                else:
                    raise e

    def _local_fallback_embed(self, texts: List[str]) -> List[List[float]]:
        """Fast fallback: hash-projected normalized vectors matching self.dim."""
        vectors = []
        dim = self.dim
        for text in texts:
            vec = np.zeros(dim, dtype=np.float32)
            words = text.lower().split()
            if not words:
                vectors.append(vec.tolist())
                continue
            for w in words:
                h = hash(w) % dim
                vec[h] += 1.0
            norm = np.linalg.norm(vec)
            if norm > 0:
                vec = vec / norm
            vectors.append(vec.tolist())
        return vectors
