import uuid
import re
from typing import List, Dict, Any, Tuple
from datetime import datetime
from ingestion.parsers import DocumentElement

class Chunk:
    """Represents a text chunk with rich metadata."""
    def __init__(
        self,
        chunk_id: str,
        text: str,
        source_filename: str,
        parent_id: str,
        is_parent: bool = False,
        page_number: int | None = None,
        sheet_name: str | None = None,
        section_heading: str | None = "General",
        element_type: str = "text",
        upload_timestamp: str | None = None,
        metadata: Dict[str, Any] | None = None
    ):
        self.chunk_id = chunk_id
        self.text = text
        self.source_filename = source_filename
        self.document_id = re.sub(r"[^a-zA-Z0-9_]", "_", source_filename).lower()
        self.parent_id = parent_id
        self.is_parent = is_parent
        self.page_number = page_number
        self.sheet_name = sheet_name
        self.section_heading = section_heading or "General"
        self.subsection_heading = (metadata or {}).get("subsection_heading", "")
        self.source_location = (
            f"p. {page_number}" if page_number else (f"Sheet: {sheet_name}" if sheet_name else self.section_heading)
        )
        self.element_type = element_type
        self.upload_timestamp = upload_timestamp or datetime.utcnow().isoformat()
        self.metadata = metadata or {}

    def to_dict(self) -> Dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "document_id": self.document_id,
            "text": self.text,
            "source_filename": self.source_filename,
            "parent_id": self.parent_id,
            "is_parent": self.is_parent,
            "page_number": self.page_number,
            "sheet_name": self.sheet_name,
            "section_heading": self.section_heading,
            "subsection_heading": self.subsection_heading,
            "source_location": self.source_location,
            "element_type": self.element_type,
            "upload_timestamp": self.upload_timestamp,
            "metadata": self.metadata
        }

class ParentChildChunker:
    """
    Implements Parent-Child (Small-to-Big) chunking strategy.
    Embeds small child chunks for semantic precision, while preserving
    larger parent chunks for complete contextual comprehension during generation.
    """
    def __init__(
        self,
        parent_chunk_size: int = 1200,
        parent_overlap: int = 150,
        child_chunk_size: int = 350,
        child_overlap: int = 50
    ):
        self.parent_chunk_size = parent_chunk_size
        self.parent_overlap = parent_overlap
        self.child_chunk_size = child_chunk_size
        self.child_overlap = child_overlap

    def chunk_elements(
        self,
        elements: List[DocumentElement],
        source_filename: str,
        upload_timestamp: str | None = None
    ) -> Tuple[List[Chunk], List[Chunk]]:
        """
        Processes document elements and produces (parent_chunks, child_chunks).
        """
        ts = upload_timestamp or datetime.utcnow().isoformat()
        parent_chunks: List[Chunk] = []
        child_chunks: List[Chunk] = []

        file_slug = re.sub(r"[^a-zA-Z0-9_]", "_", source_filename)[:30]

        parent_counter = 0

        for elem in elements:
            # If the element is a table or header, treat with specialized preservation
            if elem.element_type == "table":
                parent_counter += 1
                pid = f"{file_slug}_p_{parent_counter}"
                
                # Context enriched table text
                header_context = f"[Table from {elem.source_filename} | Section: {elem.section_heading}]\n"
                full_table_text = header_context + elem.text

                parent_chunk = Chunk(
                    chunk_id=pid,
                    text=full_table_text,
                    source_filename=source_filename,
                    parent_id=pid,
                    is_parent=True,
                    page_number=elem.page_number,
                    sheet_name=elem.sheet_name,
                    section_heading=elem.section_heading,
                    element_type="table",
                    upload_timestamp=ts,
                    metadata=elem.metadata
                )
                parent_chunks.append(parent_chunk)

                # If table is compact (<800 chars), single child == parent
                if len(full_table_text) <= 800:
                    cid = f"{pid}_c_0"
                    child_chunks.append(Chunk(
                        chunk_id=cid,
                        text=full_table_text,
                        source_filename=source_filename,
                        parent_id=pid,
                        is_parent=False,
                        page_number=elem.page_number,
                        sheet_name=elem.sheet_name,
                        section_heading=elem.section_heading,
                        element_type="table",
                        upload_timestamp=ts,
                        metadata=elem.metadata
                    ))
                else:
                    # Break table rows into small children with column headers preserved
                    lines = elem.text.split("\n")
                    header_lines = lines[:2] if len(lines) >= 2 else lines[:1]
                    data_lines = lines[2:] if len(lines) >= 2 else []

                    row_batch = []
                    sub_idx = 0
                    for row in data_lines:
                        row_batch.append(row)
                        if len("\n".join(row_batch)) >= self.child_chunk_size:
                            child_text = "\n".join(header_lines + row_batch)
                            cid = f"{pid}_c_{sub_idx}"
                            child_chunks.append(Chunk(
                                chunk_id=cid,
                                text=child_text,
                                source_filename=source_filename,
                                parent_id=pid,
                                is_parent=False,
                                page_number=elem.page_number,
                                sheet_name=elem.sheet_name,
                                section_heading=elem.section_heading,
                                element_type="table",
                                upload_timestamp=ts,
                                metadata=elem.metadata
                            ))
                            row_batch = []
                            sub_idx += 1
                    if row_batch:
                        child_text = "\n".join(header_lines + row_batch)
                        cid = f"{pid}_c_{sub_idx}"
                        child_chunks.append(Chunk(
                            chunk_id=cid,
                            text=child_text,
                            source_filename=source_filename,
                            parent_id=pid,
                            is_parent=False,
                            page_number=elem.page_number,
                            sheet_name=elem.sheet_name,
                            section_heading=elem.section_heading,
                            element_type="table",
                            upload_timestamp=ts,
                            metadata=elem.metadata
                        ))
                continue

            # Text elements: Split into parent windows recursively
            parents_text = self._recursive_split(
                elem.text,
                target_size=self.parent_chunk_size,
                overlap=self.parent_overlap
            )

            for p_txt in parents_text:
                if not p_txt.strip():
                    continue
                parent_counter += 1
                pid = f"{file_slug}_p_{parent_counter}"
                
                # Prepend section heading context if available
                enriched_parent_text = f"[{elem.section_heading}]\n{p_txt}" if elem.section_heading != "General" else p_txt

                parent_chunk = Chunk(
                    chunk_id=pid,
                    text=enriched_parent_text,
                    source_filename=source_filename,
                    parent_id=pid,
                    is_parent=True,
                    page_number=elem.page_number,
                    sheet_name=elem.sheet_name,
                    section_heading=elem.section_heading,
                    element_type=elem.element_type,
                    upload_timestamp=ts,
                    metadata=elem.metadata
                )
                parent_chunks.append(parent_chunk)

                # Now split parent into small children for granular vector matching
                children_text = self._recursive_split(
                    enriched_parent_text,
                    target_size=self.child_chunk_size,
                    overlap=self.child_overlap
                )

                for c_idx, c_txt in enumerate(children_text):
                    if not c_txt.strip():
                        continue
                    cid = f"{pid}_c_{c_idx}"
                    child_chunks.append(Chunk(
                        chunk_id=cid,
                        text=c_txt,
                        source_filename=source_filename,
                        parent_id=pid,
                        is_parent=False,
                        page_number=elem.page_number,
                        sheet_name=elem.sheet_name,
                        section_heading=elem.section_heading,
                        element_type=elem.element_type,
                        upload_timestamp=ts,
                        metadata=elem.metadata
                    ))

        return parent_chunks, child_chunks

    def _recursive_split(self, text: str, target_size: int, overlap: int) -> List[str]:
        """Splits text recursively by double newline, single newline, sentences, and words."""
        if len(text) <= target_size:
            return [text.strip()] if text.strip() else []

        separators = ["\n\n", "\n", ". ", "? ", "! ", " "]
        return self._split_with_separators(text, target_size, overlap, separators)

    def _split_with_separators(
        self, text: str, target_size: int, overlap: int, separators: List[str]
    ) -> List[str]:
        chunks: List[str] = []
        if not separators:
            # Fallback to hard character slicing
            step = max(1, target_size - overlap)
            for i in range(0, len(text), step):
                chunks.append(text[i : i + target_size])
            return chunks

        sep = separators[0]
        remaining_seps = separators[1:]
        splits = text.split(sep)

        current_chunk = []
        current_len = 0

        def _overlap_tail(segs: List[str], sep_str: str) -> List[str]:
            if overlap <= 0 or not segs:
                return []
            tail: List[str] = []
            acc = 0
            for s in reversed(segs):
                if acc + len(s) > overlap and tail:
                    break
                tail.insert(0, s)
                acc += len(s) + len(sep_str)
            return tail

        for segment in splits:
            seg_len = len(segment) + len(sep)
            if seg_len > target_size and remaining_seps:
                # Sub-split larger segment with finer separators
                sub_chunks = self._split_with_separators(segment, target_size, overlap, remaining_seps)
                for sc in sub_chunks:
                    if current_len + len(sc) > target_size and current_chunk:
                        chunk_str = sep.join(current_chunk).strip()
                        if chunk_str:
                            chunks.append(chunk_str)
                        tail = _overlap_tail(current_chunk, sep)
                        current_chunk = tail + [sc]
                        current_len = sum(len(x) + len(sep) for x in current_chunk)
                    else:
                        current_chunk.append(sc)
                        current_len += len(sc) + len(sep)
            else:
                if current_len + seg_len > target_size and current_chunk:
                    chunk_str = sep.join(current_chunk).strip()
                    if chunk_str:
                        chunks.append(chunk_str)
                    tail = _overlap_tail(current_chunk, sep)
                    current_chunk = tail + [segment]
                    current_len = sum(len(x) + len(sep) for x in current_chunk)
                else:
                    current_chunk.append(segment)
                    current_len += seg_len

        if current_chunk:
            chunk_str = sep.join(current_chunk).strip()
            if chunk_str:
                chunks.append(chunk_str)

        return chunks
