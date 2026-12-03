import os
import json
import logging
from typing import List, Dict, Any, Optional
from datetime import datetime
from ingestion.parsers import DocumentParser, DocumentElement
from ingestion.chunker import ParentChildChunker, Chunk

logger = logging.getLogger(__name__)

class DocumentRegistry:
    """Persistent storage for document metadata records."""
    def __init__(self, data_dir: str = "data"):
        self.data_dir = data_dir
        os.makedirs(self.data_dir, exist_ok=True)
        self.meta_file = os.path.join(self.data_dir, "documents_registry.json")
        self._registry: Dict[str, Dict[str, Any]] = {}
        self._load()

    def _load(self):
        if os.path.exists(self.meta_file):
            try:
                with open(self.meta_file, "r", encoding="utf-8") as f:
                    self._registry = json.load(f)
            except Exception as e:
                logger.error(f"Error loading registry: {e}")
                self._registry = {}
        else:
            self._registry = {}

    def _save(self):
        try:
            with open(self.meta_file, "w", encoding="utf-8") as f:
                json.dump(self._registry, f, indent=2, ensure_ascii=False)
        except Exception as e:
            logger.error(f"Error saving registry: {e}")

    def add_document(self, filename: str, doc_info: Dict[str, Any]):
        self._registry[filename] = doc_info
        self._save()

    def remove_document(self, filename: str) -> bool:
        if filename in self._registry:
            del self._registry[filename]
            self._save()
            return True
        return False

    def get_document(self, filename: str) -> Optional[Dict[str, Any]]:
        return self._registry.get(filename)

    def list_documents(self) -> List[Dict[str, Any]]:
        return list(self._registry.values())

    def clear(self):
        self._registry = {}
        self._save()
