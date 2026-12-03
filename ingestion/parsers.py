import os
import re
import csv
import json
import sqlite3
import tempfile
import io
import logging
from typing import List, Dict, Any, Optional
from datetime import datetime
import fitz  # PyMuPDF
from bs4 import BeautifulSoup
import docx
import openpyxl

logger = logging.getLogger(__name__)

def _ocr_page_with_gemini(page_pixmap, page_num: int) -> str:
    """
    Uses Gemini Vision (gemini-3.5-flash-lite) to OCR a scanned page image.
    Returns extracted text, or empty string on failure.
    """
    try:
        api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if not api_key:
            return ""
        from google import genai
        from google.genai import types
        client = genai.Client(api_key=api_key)
        img_bytes = page_pixmap.tobytes("png")
        resp = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=[
                types.Part.from_bytes(data=img_bytes, mime_type="image/png"),
                "Extract ALL text from this document image exactly as written. "
                "Preserve question numbers, section headings, marks, tables, bullet points, and formatting. "
                "Do not add commentary or summaries — output only the extracted text."
            ]
        )
        text = resp.text.strip() if resp.text else ""
        logger.info(f"Vision OCR page {page_num}: extracted {len(text)} chars")
        return text
    except Exception as e:
        logger.warning(f"Gemini Vision OCR failed for page {page_num}: {e}")
        return ""

class DocumentElement:
    """Represents a structural element parsed from a document."""
    def __init__(
        self,
        text: str,
        source_filename: str,
        page_number: Optional[int] = None,
        sheet_name: Optional[str] = None,
        section_heading: Optional[str] = None,
        element_type: str = "text",  # "text", "table", "header", "list"
        metadata: Optional[Dict[str, Any]] = None
    ):
        self.text = text.strip()
        self.source_filename = source_filename
        self.page_number = page_number
        self.sheet_name = sheet_name
        self.section_heading = section_heading or "General"
        self.element_type = element_type
        self.metadata = metadata or {}

    def to_dict(self) -> Dict[str, Any]:
        return {
            "text": self.text,
            "source_filename": self.source_filename,
            "page_number": self.page_number,
            "sheet_name": self.sheet_name,
            "section_heading": self.section_heading,
            "element_type": self.element_type,
            "metadata": self.metadata
        }

class DocumentParser:
    """Multi-format parser preserving structure, tables, and page metadata."""

    @staticmethod
    def parse_pdf(file_bytes: bytes, filename: str) -> List[DocumentElement]:
        elements: List[DocumentElement] = []
        doc = fitz.open(stream=file_bytes, filetype="pdf")
        current_heading = "Introduction"

        for page_idx, page in enumerate(doc):
            page_num = page_idx + 1
            
            # 1. Extract tables first if PyMuPDF table finder is available
            table_bboxes = []
            try:
                tabs = page.find_tables()
                if tabs and tabs.tables:
                    for tab in tabs:
                        table_data = tab.extract()
                        if table_data and len(table_data) > 0:
                            # Format table as Markdown table
                            headers = [str(c or "").strip() for c in table_data[0]]
                            rows = []
                            for row in table_data[1:]:
                                rows.append([str(c or "").strip() for c in row])
                            
                            md_table = DocumentParser._format_markdown_table(headers, rows)
                            if md_table:
                                elements.append(DocumentElement(
                                    text=md_table,
                                    source_filename=filename,
                                    page_number=page_num,
                                    section_heading=current_heading,
                                    element_type="table",
                                    metadata={"table_rows": len(rows), "table_cols": len(headers)}
                                ))
                                table_bboxes.append(tab.bbox)
            except Exception:
                pass

            # 2. Extract text blocks
            blocks = page.get_text("blocks")
            # blocks format: (x0, y0, x1, y1, text, block_no, block_type)
            # block_type 0 is text, 1 is image
            page_text_accum = []
            for b in blocks:
                if b[6] == 0:  # text block
                    bbox = (b[0], b[1], b[2], b[3])
                    # Check if block falls inside an extracted table to prevent duplicate text
                    inside_table = False
                    for tb in table_bboxes:
                        if (bbox[0] >= tb[0] - 2 and bbox[1] >= tb[1] - 2 and 
                            bbox[2] <= tb[2] + 2 and bbox[3] <= tb[3] + 2):
                            inside_table = True
                            break
                    if inside_table:
                        continue

                    txt = b[4].strip()
                    if not txt:
                        continue

                    # Heading heuristic: short text, bold/capitalized or numbered heading pattern
                    if len(txt) < 80 and re.match(r"^(\d+(\.\d+)*\s+[A-Z]|CHAPTER|SECTION|[A-Z\s]{4,})", txt):
                        current_heading = txt.split("\n")[0]
                        elements.append(DocumentElement(
                            text=txt,
                            source_filename=filename,
                            page_number=page_num,
                            section_heading=current_heading,
                            element_type="header"
                        ))
                    else:
                        page_text_accum.append(txt)

            if page_text_accum:
                combined_page_text = "\n\n".join(page_text_accum)
                elements.append(DocumentElement(
                    text=combined_page_text,
                    source_filename=filename,
                    page_number=page_num,
                    section_heading=current_heading,
                    element_type="text"
                ))

            # OCR Fallback check if text is empty for scanned PDF page
            if not page_text_accum and not table_bboxes:
                pix = page.get_pixmap(matrix=fitz.Matrix(2.0, 2.0))
                ocr_text = _ocr_page_with_gemini(pix, page_num)
                if ocr_text:
                    elements.append(DocumentElement(
                        text=ocr_text,
                        source_filename=filename,
                        page_number=page_num,
                        section_heading=f"Page {page_num} (OCR)",
                        element_type="text",
                        metadata={"ocr": True}
                    ))
                else:
                    elements.append(DocumentElement(
                        text=f"[Scanned Page {page_num}: text layer empty or image only]",
                        source_filename=filename,
                        page_number=page_num,
                        section_heading=current_heading,
                        element_type="text"
                    ))

        doc.close()
        return elements

    @staticmethod
    def parse_docx(file_bytes: bytes, filename: str) -> List[DocumentElement]:
        elements: List[DocumentElement] = []
        doc = docx.Document(io.BytesIO(file_bytes))
        current_heading = "General"
        page_approx = 1
        para_count = 0
        section_buffer: List[str] = []
        section_start_page = 1

        def flush_buffer():
            if section_buffer:
                elements.append(DocumentElement(
                    text="\n\n".join(section_buffer),
                    source_filename=filename,
                    page_number=section_start_page,
                    section_heading=current_heading,
                    element_type="text"
                ))
                section_buffer.clear()

        for para in doc.paragraphs:
            txt = para.text.strip()
            if not txt:
                continue
            para_count += 1
            if para_count % 15 == 0:
                page_approx += 1

            if para.style.name.startswith("Heading") or (len(txt) < 80 and re.match(r"^\d+(\.\d+)*\s+", txt)):
                flush_buffer()
                current_heading = txt
                section_start_page = page_approx
                section_buffer.append(txt)
            else:
                if not section_buffer:
                    section_start_page = page_approx
                section_buffer.append(txt)

        flush_buffer()

        # Extract Tables
        for table in doc.tables:
            rows_data = []
            for row in table.rows:
                cells = [c.text.strip() for c in row.cells]
                rows_data.append(cells)
            if rows_data:
                headers = rows_data[0]
                rows = rows_data[1:] if len(rows_data) > 1 else []
                md_table = DocumentParser._format_markdown_table(headers, rows)
                if md_table:
                    elements.append(DocumentElement(
                        text=md_table,
                        source_filename=filename,
                        page_number=page_approx,
                        section_heading=current_heading,
                        element_type="table"
                    ))

        return elements

    @staticmethod
    def parse_excel(file_bytes: bytes, filename: str) -> List[DocumentElement]:
        elements: List[DocumentElement] = []
        wb = openpyxl.load_workbook(io.BytesIO(file_bytes), data_only=True)
        for sheet_name in wb.sheetnames:
            sheet = wb[sheet_name]
            rows_data = []
            for row in sheet.iter_rows(values_only=True):
                if any(c is not None for c in row):
                    rows_data.append([str(c) if c is not None else "" for c in row])
            
            if not rows_data:
                continue
            headers = rows_data[0]
            rows = rows_data[1:]
            
            # Format in batches of 30 rows if table is large to keep context clean
            batch_size = 30
            if not rows:
                md_table = DocumentParser._format_markdown_table(headers, [])
                elements.append(DocumentElement(
                    text=md_table,
                    source_filename=filename,
                    sheet_name=sheet_name,
                    section_heading=f"Sheet: {sheet_name}",
                    element_type="table"
                ))
            else:
                for i in range(0, len(rows), batch_size):
                    chunk_rows = rows[i:i + batch_size]
                    md_table = DocumentParser._format_markdown_table(headers, chunk_rows)
                    elements.append(DocumentElement(
                        text=md_table,
                        source_filename=filename,
                        sheet_name=sheet_name,
                        section_heading=f"Sheet: {sheet_name} (Rows {i+1}-{i+len(chunk_rows)})",
                        element_type="table",
                        metadata={"start_row": i+1, "end_row": i+len(chunk_rows)}
                    ))
        return elements

    @staticmethod
    def parse_csv(file_bytes: bytes, filename: str) -> List[DocumentElement]:
        elements: List[DocumentElement] = []
        text_content = file_bytes.decode("utf-8", errors="replace")
        reader = csv.reader(io.StringIO(text_content))
        rows = list(reader)
        if not rows:
            return elements

        headers = rows[0]
        data_rows = rows[1:]
        batch_size = 25

        # Add CSV summary element (row count, columns, low-cardinality distributions)
        if data_rows:
            from collections import Counter
            summary_lines = [
                f"CSV File: {filename} (Total Rows: {len(data_rows)})",
                f"Columns: {', '.join(headers)}"
            ]
            for col_idx, col_name in enumerate(headers):
                vals = [r[col_idx].strip() for r in data_rows if col_idx < len(r) and r[col_idx].strip()]
                if not vals:
                    continue
                unique_vals = set(vals)
                if 1 <= len(unique_vals) <= 12:
                    counts = Counter(vals).most_common(12)
                    dist_str = ", ".join(f"{k}: {v}" for k, v in counts)
                    summary_lines.append(f"  Value Counts [{col_name}]: {dist_str}")
            elements.append(DocumentElement(
                text="\n".join(summary_lines),
                source_filename=filename,
                section_heading="CSV Dataset Summary",
                element_type="text",
                metadata={"row_count": len(data_rows)}
            ))

        if not data_rows:
            md_table = DocumentParser._format_markdown_table(headers, [])
            elements.append(DocumentElement(
                text=md_table,
                source_filename=filename,
                section_heading="CSV Data",
                element_type="table"
            ))
        else:
            for i in range(0, len(data_rows), batch_size):
                chunk_rows = data_rows[i:i + batch_size]
                md_table = DocumentParser._format_markdown_table(headers, chunk_rows)
                elements.append(DocumentElement(
                    text=md_table,
                    source_filename=filename,
                    section_heading=f"CSV Rows {i+1}-{i+len(chunk_rows)}",
                    element_type="table",
                    metadata={"start_row": i+1, "end_row": i+len(chunk_rows)}
                ))
        return elements

    @staticmethod
    def parse_markdown(file_bytes: bytes, filename: str) -> List[DocumentElement]:
        elements: List[DocumentElement] = []
        text = file_bytes.decode("utf-8", errors="replace")
        lines = text.split("\n")
        current_heading = "General"
        buffer = []
        page_est = 1
        line_count = 0

        for line in lines:
            line_count += 1
            if line_count % 45 == 0:
                page_est += 1

            heading_match = re.match(r"^(#{1,6})\s+(.+)$", line.strip())
            if heading_match:
                if buffer:
                    elements.append(DocumentElement(
                        text="\n".join(buffer),
                        source_filename=filename,
                        page_number=page_est,
                        section_heading=current_heading,
                        element_type="text"
                    ))
                    buffer = []
                current_heading = heading_match.group(2).strip()
                elements.append(DocumentElement(
                    text=line.strip(),
                    source_filename=filename,
                    page_number=page_est,
                    section_heading=current_heading,
                    element_type="header"
                ))
            else:
                buffer.append(line)

        if buffer:
            elements.append(DocumentElement(
                text="\n".join(buffer),
                source_filename=filename,
                page_number=page_est,
                section_heading=current_heading,
                element_type="text"
            ))
        return elements

    @staticmethod
    def parse_html(file_bytes: bytes, filename: str) -> List[DocumentElement]:
        elements: List[DocumentElement] = []
        soup = BeautifulSoup(file_bytes, "html.parser")
        current_heading = "General"
        section_buffer: List[str] = []

        # Remove script, style, nav, footer noise
        for script in soup(["script", "style", "noscript", "svg"]):
            script.decompose()

        def flush_html_buf():
            if section_buffer:
                elements.append(DocumentElement(
                    text="\n\n".join(section_buffer),
                    source_filename=filename,
                    section_heading=current_heading,
                    element_type="text"
                ))
                section_buffer.clear()

        for el in soup.find_all(["h1", "h2", "h3", "h4", "h5", "h6", "p", "table", "ul", "ol"]):
            tag_name = el.name.lower()
            if tag_name.startswith("h"):
                h_txt = el.get_text(" ", strip=True)
                if h_txt:
                    flush_html_buf()
                    current_heading = h_txt
                    section_buffer.append(h_txt)
            elif tag_name == "table":
                flush_html_buf()
                rows_data = []
                for tr in el.find_all("tr"):
                    cells = [td.get_text(" ", strip=True) for td in tr.find_all(["th", "td"])]
                    if cells:
                        rows_data.append(cells)
                if rows_data:
                    headers = rows_data[0]
                    rows = rows_data[1:] if len(rows_data) > 1 else []
                    md_table = DocumentParser._format_markdown_table(headers, rows)
                    elements.append(DocumentElement(
                        text=md_table,
                        source_filename=filename,
                        section_heading=current_heading,
                        element_type="table"
                    ))
            else:
                txt = el.get_text(" ", strip=True)
                if txt:
                    section_buffer.append(txt)

        flush_html_buf()
        return elements

    @staticmethod
    def parse_json(file_bytes: bytes, filename: str) -> List[DocumentElement]:
        """Parses JSON arrays, JSON objects, or JSONL files into structured record batches."""
        elements: List[DocumentElement] = []
        text = file_bytes.decode("utf-8", errors="replace").strip()
        if not text:
            return elements

        records: List[Any] = []
        try:
            parsed = json.loads(text)
            if isinstance(parsed, list):
                records = parsed
            elif isinstance(parsed, dict):
                # If dict wraps a main list (e.g. {"events": [...]}), expand or format keys
                list_keys = [k for k, v in parsed.items() if isinstance(v, list) and len(v) > 0]
                if len(list_keys) == 1:
                    records = parsed[list_keys[0]]
                else:
                    for k, v in parsed.items():
                        val_str = json.dumps(v, ensure_ascii=False, indent=2) if isinstance(v, (dict, list)) else str(v)
                        elements.append(DocumentElement(
                            text=f"{k}: {val_str}",
                            source_filename=filename,
                            section_heading=f"JSON Key: {k}",
                            element_type="text"
                        ))
                    return elements
        except json.JSONDecodeError:
            # Try JSONL (one JSON object per line)
            for line in text.splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError:
                    records.append(line)

        if not records:
            return elements

        batch_size = 10
        for i in range(0, len(records), batch_size):
            batch = records[i:i + batch_size]
            formatted_items = []
            for idx, rec in enumerate(batch, start=i + 1):
                if isinstance(rec, dict):
                    lines = [f"Record #{idx}:"]
                    for k, v in rec.items():
                        v_str = json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else str(v)
                        lines.append(f"  {k}: {v_str}")
                    formatted_items.append("\n".join(lines))
                else:
                    formatted_items.append(f"Record #{idx}: {rec}")

            elements.append(DocumentElement(
                text="\n\n".join(formatted_items),
                source_filename=filename,
                section_heading=f"JSON Records {i + 1}-{i + len(batch)}",
                element_type="text",
                metadata={"start_record": i + 1, "end_record": i + len(batch)}
            ))
        return elements

    @staticmethod
    def parse_log(file_bytes: bytes, filename: str) -> List[DocumentElement]:
        """Parses line-oriented .log files in 30-line windows preserving line numbers."""
        elements: List[DocumentElement] = []
        text = file_bytes.decode("utf-8", errors="replace")
        lines = [ln.rstrip() for ln in text.splitlines() if ln.strip()]
        if not lines:
            return elements

        batch_size = 60
        for i in range(0, len(lines), batch_size):
            batch = lines[i:i + batch_size]
            numbered = [f"[Line {i + j + 1}] {ln}" for j, ln in enumerate(batch)]
            elements.append(DocumentElement(
                text="\n".join(numbered),
                source_filename=filename,
                section_heading=f"Log Lines {i + 1}-{i + len(batch)}",
                element_type="text",
                metadata={"start_line": i + 1, "end_line": i + len(batch)}
            ))
        return elements

    @staticmethod
    def parse_sqlite(file_bytes: bytes, filename: str) -> List[DocumentElement]:
        """
        Parses SQLite (.db / .sqlite) databases: extracts table schemas,
        row counts, automatic categorical/numeric summaries, and row batches.
        """
        elements: List[DocumentElement] = []
        tmp_path = None
        try:
            with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as tmp:
                tmp.write(file_bytes)
                tmp_path = tmp.name

            conn = sqlite3.connect(tmp_path)
            cursor = conn.cursor()
            cursor.execute("SELECT name, sql FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%';")
            tables = cursor.fetchall()

            for table_name, create_sql in tables:
                cursor.execute(f'PRAGMA table_info("{table_name}");')
                cols_info = cursor.fetchall()
                col_names = [c[1] for c in cols_info]

                cursor.execute(f'SELECT COUNT(*) FROM "{table_name}";')
                row_count = cursor.fetchone()[0]

                # Build general schema + summary statistics element for the table
                summary_lines = [
                    f"Table: {table_name} (Total Rows: {row_count})",
                    f"Columns: {', '.join(col_names)}",
                    f"Schema: {create_sql}"
                ]

                # Auto-compute distributions for low-cardinality columns (<=12 distinct values)
                for c_info in cols_info:
                    c_name = c_info[1]
                    c_type = (c_info[2] or "").upper()
                    try:
                        if any(t in c_type for t in ("INT", "REAL", "NUM", "FLOAT", "DEC")):
                            cursor.execute(
                                f'SELECT MIN("{c_name}"), MAX("{c_name}"), AVG("{c_name}"), SUM("{c_name}") FROM "{table_name}";'
                            )
                            mn, mx, avg_v, sm = cursor.fetchone()
                            if mn is not None:
                                summary_lines.append(
                                    f"  Numeric Summary [{c_name}]: min={mn}, max={mx}, avg={round(avg_v, 2) if avg_v is not None else 'N/A'}, sum={sm}"
                                )
                        else:
                            cursor.execute(f'SELECT COUNT(DISTINCT "{c_name}") FROM "{table_name}";')
                            distinct_cnt = cursor.fetchone()[0]
                            if 1 <= distinct_cnt <= 12:
                                cursor.execute(
                                    f'SELECT "{c_name}", COUNT(*) FROM "{table_name}" GROUP BY "{c_name}" ORDER BY COUNT(*) DESC;'
                                )
                                dist = cursor.fetchall()
                                dist_str = ", ".join(f"{val}: {cnt}" for val, cnt in dist)
                                summary_lines.append(f"  Value Counts [{c_name}]: {dist_str}")
                    except Exception:
                        pass

                elements.append(DocumentElement(
                    text="\n".join(summary_lines),
                    source_filename=filename,
                    sheet_name=table_name,
                    section_heading=f"SQLite Table Summary: {table_name}",
                    element_type="text",
                    metadata={"table": table_name, "row_count": row_count}
                ))

                # Extract rows in batches of 25 as Markdown tables
                if row_count > 0:
                    cursor.execute(f'SELECT * FROM "{table_name}";')
                    all_rows = cursor.fetchall()
                    batch_size = 25
                    for i in range(0, len(all_rows), batch_size):
                        chunk_rows = [
                            [str(v) if v is not None else "" for v in r]
                            for r in all_rows[i:i + batch_size]
                        ]
                        md_table = DocumentParser._format_markdown_table(col_names, chunk_rows)
                        elements.append(DocumentElement(
                            text=md_table,
                            source_filename=filename,
                            sheet_name=table_name,
                            section_heading=f"SQLite Table {table_name} (Rows {i + 1}-{i + len(chunk_rows)})",
                            element_type="table",
                            metadata={"table": table_name, "start_row": i + 1, "end_row": i + len(chunk_rows)}
                        ))

            conn.close()
        except Exception as e:
            logger.error(f"SQLite parsing failed for {filename}: {e}")
        finally:
            if tmp_path and os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except Exception:
                    pass
        return elements

    @staticmethod
    def parse_txt(file_bytes: bytes, filename: str) -> List[DocumentElement]:
        text = file_bytes.decode("utf-8", errors="replace")
        paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
        elements: List[DocumentElement] = []
        page_approx = 1

        for i, para in enumerate(paragraphs):
            if i > 0 and i % 5 == 0:
                page_approx += 1
            elements.append(DocumentElement(
                text=para,
                source_filename=filename,
                page_number=page_approx,
                section_heading="General Content",
                element_type="text"
            ))
        return elements

    @staticmethod
    def parse(file_bytes: bytes, filename: str) -> List[DocumentElement]:
        ext = os.path.splitext(filename)[1].lower()
        if ext == ".pdf":
            return DocumentParser.parse_pdf(file_bytes, filename)
        elif ext in [".docx", ".doc"]:
            return DocumentParser.parse_docx(file_bytes, filename)
        elif ext in [".xlsx", ".xls"]:
            return DocumentParser.parse_excel(file_bytes, filename)
        elif ext == ".csv":
            return DocumentParser.parse_csv(file_bytes, filename)
        elif ext in [".md", ".markdown"]:
            return DocumentParser.parse_markdown(file_bytes, filename)
        elif ext in [".html", ".htm"]:
            return DocumentParser.parse_html(file_bytes, filename)
        elif ext in [".json", ".jsonl"]:
            return DocumentParser.parse_json(file_bytes, filename)
        elif ext == ".log":
            return DocumentParser.parse_log(file_bytes, filename)
        elif ext in [".db", ".sqlite", ".sqlite3"]:
            return DocumentParser.parse_sqlite(file_bytes, filename)
        elif ext in [".txt", ".yaml", ".yml"]:
            return DocumentParser.parse_txt(file_bytes, filename)
        else:
            # Fallback to plain text decoding
            return DocumentParser.parse_txt(file_bytes, filename)

    @staticmethod
    def _format_markdown_table(headers: List[str], rows: List[List[str]]) -> str:
        if not headers and not rows:
            return ""
        if not headers and rows:
            headers = [f"Col {i+1}" for i in range(len(rows[0]))]

        # Clean pipe characters to prevent breaking table syntax
        clean_headers = [h.replace("|", "\\|").replace("\n", " ") for h in headers]
        header_line = "| " + " | ".join(clean_headers) + " |"
        sep_line = "| " + " | ".join(["---"] * len(clean_headers)) + " |"

        row_lines = []
        for row in rows:
            # Pad row if shorter than headers
            padded = list(row) + [""] * max(0, len(headers) - len(row))
            clean_cells = [str(c).replace("|", "\\|").replace("\n", " ") for c in padded[:len(headers)]]
            row_lines.append("| " + " | ".join(clean_cells) + " |")

        return "\n".join([header_line, sep_line] + row_lines)
