import os
from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    APP_NAME: str = "Advanced RAG Chatbot"
    GEMINI_API_KEY: str = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or ""
    EMBEDDING_MODEL: str = os.environ.get("EMBEDDING_MODEL", "gemini-embedding-001")
    LLM_MODEL: str = os.environ.get("LLM_MODEL", "gemini-3.5-flash-lite")
    RERANKER_MODEL: str = os.environ.get("RERANKER_MODEL", "ms-marco-TinyBERT-L-2-v2")
    
    DATA_DIR: str = os.environ.get("DATA_DIR", "data")
    CHROMA_DIR: str = os.path.join(DATA_DIR, "chroma")
    BM25_DIR: str = os.path.join(DATA_DIR, "bm25")
    
    # RAG pipeline parameters
    DEFAULT_TOP_K: int = 5
    RETRIEVAL_CANDIDATE_POOL: int = 15
    DEFAULT_USE_HYBRID: bool = True
    DEFAULT_USE_RERANKER: bool = True
    DEFAULT_MULTI_QUERY: bool = False
    ENABLE_QUERY_DECOMPOSITION: bool = True
    MAX_REPAIR_ATTEMPTS: int = 2
    DEBUG_RETRIEVAL: bool = False
    PARENT_CHUNK_SIZE: int = 1200
    CHILD_CHUNK_SIZE: int = 350

    class Config:
        env_file = ".env"
        extra = "allow"

settings = Settings()
