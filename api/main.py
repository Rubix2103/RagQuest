import os
import logging
from typing import List, Dict, Any, Optional
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from api.config import settings
from api.rag_pipeline import AdvancedRAGPipeline

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

app = FastAPI(title=settings.APP_NAME, version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize Pipeline singleton
pipeline = AdvancedRAGPipeline()

class ChatRequest(BaseModel):
    query: str
    history: Optional[List[Dict[str, str]]] = []
    top_k: int = 5
    use_hybrid: bool = True
    use_reranker: bool = True
    use_multi_query: bool = False
    enable_decomposition: bool = True
    debug: bool = False

@app.get("/api/health")
def health_check():
    return {
        "status": "ok",
        "llm_model": settings.LLM_MODEL,
        "embedding_model": settings.EMBEDDING_MODEL,
        "reranker_model": settings.RERANKER_MODEL,
        "api_key_configured": bool(settings.GEMINI_API_KEY),
        "indexed_documents_count": len(pipeline.list_documents())
    }

@app.post("/api/upload")
async def upload_documents(files: List[UploadFile] = File(...)):
    results = []
    errors = []

    for file in files:
        try:
            content = await file.read()
            if not content:
                errors.append({"filename": file.filename, "error": "File is empty."})
                continue
            doc_meta = pipeline.ingest_file(content, file.filename)
            results.append({"filename": file.filename, "status": "indexed", "metadata": doc_meta})
        except Exception as e:
            logger.error(f"Failed to ingest '{file.filename}': {e}")
            errors.append({"filename": file.filename, "error": str(e)})

    return {
        "indexed": results,
        "errors": errors,
        "total_documents": len(pipeline.list_documents())
    }

@app.get("/api/documents")
def list_documents():
    docs = pipeline.list_documents()
    return {"documents": docs, "count": len(docs)}

@app.delete("/api/documents/{filename}")
def delete_document(filename: str):
    success = pipeline.delete_document(filename)
    if not success:
        raise HTTPException(status_code=404, detail=f"Document '{filename}' not found.")
    return {"status": "deleted", "filename": filename}

@app.post("/api/clear")
def clear_knowledge_base():
    pipeline.clear_all()
    return {"status": "cleared"}

@app.post("/api/chat")
def chat_endpoint(req: ChatRequest):
    if not req.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty.")
    try:
        res = pipeline.answer_query(
            query=req.query,
            chat_history=req.history,
            top_k=req.top_k,
            use_hybrid=req.use_hybrid,
            use_reranker=req.use_reranker,
            use_multi_query=req.use_multi_query,
            enable_decomposition=req.enable_decomposition,
            debug=req.debug
        )
        return res
    except Exception as e:
        logger.error(f"Chat error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/chat/stream")
def chat_stream_endpoint(req: ChatRequest):
    if not req.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty.")

    return StreamingResponse(
        pipeline.answer_query_stream(
            query=req.query,
            chat_history=req.history,
            top_k=req.top_k,
            use_hybrid=req.use_hybrid,
            use_reranker=req.use_reranker,
            use_multi_query=req.use_multi_query,
            enable_decomposition=req.enable_decomposition,
            debug=req.debug
        ),
        media_type="application/x-ndjson"
    )

@app.post("/api/debug/retrieve")
def debug_retrieve_endpoint(req: ChatRequest):
    if not req.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty.")
    return pipeline.retrieve_advanced(
        query=req.query,
        chat_history=req.history,
        top_k=req.top_k,
        use_hybrid=req.use_hybrid,
        use_reranker=req.use_reranker,
        use_multi_query=req.use_multi_query,
        enable_decomposition=req.enable_decomposition
    )

# Mount frontend static assets
frontend_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "frontend")
if os.path.exists(frontend_dir):
    app.mount("/static", StaticFiles(directory=frontend_dir), name="static")

    @app.get("/")
    def serve_index():
        return FileResponse(os.path.join(frontend_dir, "index.html"))
