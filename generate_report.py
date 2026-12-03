import os
from datetime import datetime
from reportlab.lib.pagesizes import LETTER
from reportlab.lib import colors
from reportlab.lib.units import inch
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak, HRFlowable
)
from reportlab.graphics.shapes import Drawing, Rect, String, Line, Polygon

# Color Palette
NAVY = colors.HexColor("#0F172A")
BLUE = colors.HexColor("#2563EB")
BLUE_LIGHT = colors.HexColor("#EFF6FF")
TEAL = colors.HexColor("#0D9488")
TEAL_LIGHT = colors.HexColor("#F0FDFA")
SLATE_DARK = colors.HexColor("#334155")
SLATE_MUTED = colors.HexColor("#64748B")
BORDER_COLOR = colors.HexColor("#CBD5E1")
ROW_ALT = colors.HexColor("#F8FAFC")

def draw_architecture_diagram() -> Drawing:
    """Draws a crisp vector system architecture diagram for Ingestion, Retrieval, and Grounded Generation."""
    d = Drawing(480, 265)

    def box(x, y, w, h, title, subtitle="", fill=BLUE_LIGHT, stroke=BLUE):
        d.add(Rect(x, y, w, h, fillColor=fill, strokeColor=stroke, strokeWidth=1.2, rx=4, ry=4))
        if subtitle:
            d.add(String(x + w/2, y + h/2 + 4, title, fontName="Helvetica-Bold", fontSize=7.5, fillColor=NAVY, textAnchor="middle"))
            d.add(String(x + w/2, y + h/2 - 7, subtitle, fontName="Helvetica", fontSize=6.5, fillColor=SLATE_DARK, textAnchor="middle"))
        else:
            d.add(String(x + w/2, y + h/2 - 3, title, fontName="Helvetica-Bold", fontSize=7.5, fillColor=NAVY, textAnchor="middle"))

    def arrow(x1, y1, x2, y2):
        d.add(Line(x1, y1, x2, y2, strokeColor=SLATE_MUTED, strokeWidth=1.1))
        # Arrowhead
        if abs(x2 - x1) > abs(y2 - y1):
            # horizontal
            dir_x = 1 if x2 > x1 else -1
            d.add(Polygon([x2, y2, x2 - 5*dir_x, y2 + 2.5, x2 - 5*dir_x, y2 - 2.5], fillColor=SLATE_MUTED, strokeColor=SLATE_MUTED))
        else:
            # vertical
            dir_y = 1 if y2 > y1 else -1
            d.add(Polygon([x2, y2, x2 - 2.5, y2 - 5*dir_y, x2 + 2.5, y2 - 5*dir_y], fillColor=SLATE_MUTED, strokeColor=SLATE_MUTED))

    # Lane 1: Ingestion Pipeline (Top)
    d.add(String(5, 250, "1. INGESTION & INDEXING PIPELINE", fontName="Helvetica-Bold", fontSize=8, fillColor=BLUE))
    box(5, 200, 95, 38, "Multi-Format Parser", "PDF, DOCX, XLSX, MD", fill=colors.white, stroke=BORDER_COLOR)
    arrow(100, 219, 120, 219)
    box(120, 200, 105, 38, "Parent-Child Chunker", "350c Child / 1200c Parent", fill=BLUE_LIGHT, stroke=BLUE)
    arrow(225, 219, 245, 219)
    box(245, 200, 105, 38, "Dense Vector Store", "ChromaDB + Gemini Emb", fill=TEAL_LIGHT, stroke=TEAL)
    arrow(350, 219, 370, 219)
    box(370, 200, 105, 38, "Sparse BM25 Index", "rank_bm25 (Exact Match)", fill=TEAL_LIGHT, stroke=TEAL)

    # Lane 2: Retrieval Pipeline (Middle)
    d.add(String(5, 165, "2. HYBRID RETRIEVAL & RERANKING PIPELINE", fontName="Helvetica-Bold", fontSize=8, fillColor=BLUE))
    box(5, 115, 95, 38, "Query Transform", "History + Multi-Query", fill=colors.white, stroke=BORDER_COLOR)
    arrow(100, 134, 120, 134)
    box(120, 115, 105, 38, "Parallel Search", "Vector Top-15 + BM25", fill=BLUE_LIGHT, stroke=BLUE)
    arrow(225, 134, 245, 134)
    box(245, 115, 105, 38, "RRF Fusion (k=60)", "Top-20 Candidates", fill=BLUE_LIGHT, stroke=BLUE)
    arrow(350, 134, 370, 134)
    box(370, 115, 105, 38, "FlashRank Reranker", "Cross-Encoder Top-5", fill=TEAL_LIGHT, stroke=TEAL)

    # Connect Retrieval to Generation
    arrow(422, 115, 422, 85)

    # Lane 3: Grounded Generation & Guardrails (Bottom)
    d.add(String(5, 82, "3. ANTI-HALLUCINATION & GENERATION LOOP", fontName="Helvetica-Bold", fontSize=8, fillColor=TEAL))
    box(340, 25, 135, 42, "Relevance Grader", "Pre-Gen Check / Refusal", fill=colors.white, stroke=TEAL)
    arrow(340, 46, 315, 46)
    box(180, 25, 135, 42, "Strict Grounded LLM", "Gemini 3.8 Flash + Citations", fill=BLUE_LIGHT, stroke=BLUE)
    arrow(180, 46, 155, 46)
    box(5, 25, 150, 42, "Faithfulness & UI Stream", "Citation Audit + NDJSON", fill=TEAL_LIGHT, stroke=TEAL)

    return d

def header_footer(canvas, doc):
    canvas.saveState()
    # Top header line (skip on page 1 cover)
    if doc.page > 1:
        canvas.setStrokeColor(BORDER_COLOR)
        canvas.setLineWidth(0.6)
        canvas.line(0.75 * inch, LETTER[1] - 0.55 * inch, LETTER[0] - 0.75 * inch, LETTER[1] - 0.55 * inch)
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(SLATE_MUTED)
        canvas.drawString(0.75 * inch, LETTER[1] - 0.48 * inch, "Production-Grade Advanced RAG Chatbot — Architecture & Design Report")
        canvas.drawRightString(LETTER[0] - 0.75 * inch, LETTER[1] - 0.48 * inch, "Technical Specification")

    # Bottom footer
    canvas.setStrokeColor(BORDER_COLOR)
    canvas.setLineWidth(0.6)
    canvas.line(0.75 * inch, 0.55 * inch, LETTER[0] - 0.75 * inch, 0.55 * inch)
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(SLATE_MUTED)
    canvas.drawString(0.75 * inch, 0.38 * inch, f"Generated {datetime.now().strftime('%B %d, %Y')}")
    canvas.drawRightString(LETTER[0] - 0.75 * inch, 0.38 * inch, f"Page {doc.page}")
    canvas.restoreState()

def build_pdf(output_path: str = "RAG_Architecture_and_Design_Report.pdf"):
    doc = SimpleDocTemplate(
        output_path,
        pagesize=LETTER,
        leftMargin=0.75 * inch,
        rightMargin=0.75 * inch,
        topMargin=0.75 * inch,
        bottomMargin=0.75 * inch,
        title="RAG Architecture and Design Report",
        author="Advanced RAG Engineering Team"
    )

    styles = getSampleStyleSheet()
    
    # Custom Styles
    title_style = ParagraphStyle(
        "DocTitle", parent=styles["Title"], fontName="Helvetica-Bold",
        fontSize=24, leading=28, textColor=NAVY, spaceAfter=8, alignment=0
    )
    subtitle_style = ParagraphStyle(
        "DocSubtitle", parent=styles["Normal"], fontName="Helvetica",
        fontSize=12, leading=16, textColor=BLUE, spaceAfter=18
    )
    h1_style = ParagraphStyle(
        "H1", parent=styles["Heading1"], fontName="Helvetica-Bold",
        fontSize=15, leading=20, textColor=NAVY, spaceBefore=16, spaceAfter=8
    )
    h2_style = ParagraphStyle(
        "H2", parent=styles["Heading2"], fontName="Helvetica-Bold",
        fontSize=11.5, leading=15, textColor=BLUE, spaceBefore=10, spaceAfter=4
    )
    body_style = ParagraphStyle(
        "Body", parent=styles["Normal"], fontName="Helvetica",
        fontSize=9.8, leading=14.5, textColor=SLATE_DARK, spaceAfter=6
    )
    bullet_style = ParagraphStyle(
        "Bullet", parent=body_style, leftIndent=16, firstLineIndent=-10, spaceAfter=4
    )
    callout_style = ParagraphStyle(
        "Callout", parent=styles["Normal"], fontName="Helvetica",
        fontSize=9.5, leading=14, textColor=NAVY, backColor=BLUE_LIGHT,
        borderColor=BLUE, borderWidth=0.8, borderPadding=10, spaceBefore=6, spaceAfter=10
    )

    story = []

    # ==================== COVER / HEADER ====================
    story.append(Spacer(1, 0.2 * inch))
    story.append(Paragraph("SYSTEM ARCHITECTURE & DESIGN REPORT", ParagraphStyle(
        "Kicker", fontName="Helvetica-Bold", fontSize=9, textColor=TEAL, spaceAfter=6
    )))
    story.append(Paragraph("Production-Grade Advanced RAG Chatbot", title_style))
    story.append(Paragraph(
        "Zero-Hallucination Document Intelligence with Parent-Child Retrieval, Hybrid RRF Search, Cross-Encoder Reranking, and Verifiable Inline Citations",
        subtitle_style
    ))
    story.append(HRFlowable(width="100%", thickness=1.5, color=BLUE, spaceAfter=16))

    # 1. Executive Summary
    story.append(Paragraph("1. Executive Summary", h1_style))
    story.append(Paragraph(
        "Enterprise teams rely on accurate information extraction across heterogeneous internal documents—including financial spreadsheets, PDF reports, technical Markdown specifications, and Word policies. Standard Large Language Models (LLMs) suffer from hallucinations, outdated parametric knowledge, and lack of verifiable provenance. Meanwhile, naive Retrieval-Augmented Generation (RAG) implementations (fixed-size chunking paired with single-pass top-k cosine search) frequently fail on exact acronyms, split tables mid-row, lose surrounding context, and fabricate answers when retrieval misses.",
        body_style
    ))
    story.append(Paragraph(
        "This project delivers a complete, production-ready <b>Advanced RAG Chatbot</b> engineered for <b>maximum retrieval precision and zero hallucination</b>. The system ingests multi-format documents while preserving structural hierarchy and tables, indexes content into a dual dense-and-sparse retrieval engine using Parent-Child (Small-to-Big) chunking, refines user queries via conversational contextualization and multi-query expansion, reranks candidates with a local Cross-Encoder, and enforces strict grounding guardrails with mandatory inline citations.",
        body_style
    ))
    story.append(Paragraph(
        "<b>Core Guarantee:</b> Every factual claim generated by the assistant is anchored to an explicit inline citation (e.g., <i>[apollo_report.pdf, p. 2]</i>). If the retrieved context lacks sufficient evidence, the system refuses speculation and outputs: <i>\"I cannot find the answer to this in the provided documents.\"</i>",
        callout_style
    ))

    # 2. System Architecture & Data Flow
    story.append(Paragraph("2. System Architecture & Data Flow", h1_style))
    story.append(Paragraph(
        "The application separates concerns into modular layers: <b>ingestion/</b>, <b>retrieval/</b>, <b>generation/</b>, <b>evaluation/</b>, <b>api/</b>, and <b>frontend/</b>. Below is the end-to-end data flow across all three operational stages.",
        body_style
    ))
    story.append(Spacer(1, 4))
    story.append(draw_architecture_diagram())
    story.append(Spacer(1, 8))

    story.append(Paragraph("2.1 Ingestion Pipeline", h2_style))
    story.append(Paragraph("• <b>Multi-Format Parsing:</b> Extracts text blocks, Markdown-formatted tables, and structural headings from PDF (PyMuPDF), DOCX (python-docx), Excel/CSV (openpyxl/csv), Markdown, HTML (BeautifulSoup4), and TXT.", bullet_style))
    story.append(Paragraph("• <b>Metadata Enrichment:</b> Every chunk is tagged with <i>source_filename</i>, <i>page_number</i> or <i>sheet_name</i>, <i>section_heading</i>, <i>chunk_id</i>, <i>parent_id</i>, and <i>upload_timestamp</i>.", bullet_style))
    story.append(Paragraph("• <b>Dual Indexing:</b> Child chunks (350 chars) are embedded via <i>gemini-embedding-001</i> into ChromaDB and tokenized into the persistent BM25 sparse index; Parent chunks (1200 chars) are stored in a fast key-value parent store.", bullet_style))

    story.append(Paragraph("2.2 Retrieval & Grounded Generation Loop", h2_style))
    story.append(Paragraph("• <b>Query Transformation:</b> Resolves pronouns using conversation history and generates query variants to bridge vocabulary gaps.", bullet_style))
    story.append(Paragraph("• <b>Hybrid Search & RRF:</b> Executes dense semantic search and sparse BM25 keyword search in parallel, merging rankings via Reciprocal Rank Fusion (k=60) into a top-20 candidate pool.", bullet_style))
    story.append(Paragraph("• <b>Reranking & Parent Expansion:</b> FlashRank cross-encoder scores the top-20 candidates jointly with the query, selecting the top-K highest-precision chunks and expanding them to their full parent context windows.", bullet_style))
    story.append(Paragraph("• <b>Guardrails & Streaming:</b> Pre-generation relevance grading filters irrelevant retrievals; strict system prompts enforce inline citations; post-generation verification audits faithfulness.", bullet_style))

    story.append(PageBreak())

    # 3. Advanced RAG Features Implemented
    story.append(Paragraph("3. Advanced RAG Features Implemented", h1_style))
    
    features = [
        ("Parent-Child (Small-to-Big) Chunking",
         "Embedding large 1,200-character passages dilutes vector representations across multiple topics, degrading cosine similarity matching. Conversely, passing tiny 350-character fragments to an LLM starves it of surrounding context. Our Parent-Child architecture embeds granular 350-char child chunks for pinpoint matching, then resolves their 1,200-char parent blocks before generation. Furthermore, tables are detected during parsing and preserved intact with column headers so rows are never severed."),
        ("Hybrid Search (Dense + BM25) with Reciprocal Rank Fusion",
         "Dense embeddings excel at conceptual synonyms ('compute expenditure' vs. 'GPU costs') but struggle with exact product SKUs, error codes, financial figures, or rare acronyms. Combining ChromaDB dense search with rank_bm25 sparse search via RRF (Score = 1/(60 + rank_dense) + 1/(60 + rank_bm25)) guarantees both semantic recall and lexical precision without brittle score-normalization tuning."),
        ("Conversational Contextualization & Multi-Query Expansion",
         "Follow-up questions like 'What was its power draw?' fail standalone retrieval due to unresolved pronouns. Our QueryTransformer rewrites follow-ups into self-contained queries using recent chat history, and generates alternative phrasings to capture diverse document terminology."),
        ("Cross-Encoder Reranking (FlashRank)",
         "Bi-encoders embed queries and documents independently, missing fine-grained token interactions. Passing the top-20 RRF candidates through a local Cross-Encoder (ms-marco-TinyBERT-L-2-v2 via ONNX Runtime) evaluates query-passage pairs jointly through full self-attention, pushing the exact answer into the top-5 slots."),
        ("Anti-Hallucination & Citation Guardrails",
         "Three layers protect against fabrication: (1) Pre-generation relevance grading flags insufficient context; (2) Deterministic low-temperature (0.1) system prompts mandate inline [filename, p. X] citations and explicit refusal when evidence is absent; (3) Post-generation auditing verifies citation validity against retrieved sources.")
    ]

    for feat_title, feat_desc in features:
        story.append(Paragraph(feat_title, h2_style))
        story.append(Paragraph(feat_desc, body_style))

    # 4. Tech Stack & Rationale
    story.append(Paragraph("4. Tech Stack & Rationale (\"What Was Used and Why\")", h1_style))
    story.append(Paragraph(
        "Every component was selected to balance retrieval accuracy, low operational latency, local reproducibility, and clean modularity.",
        body_style
    ))
    story.append(Spacer(1, 6))

    table_data = [
        ["Layer", "Technology Chosen", "Rationale & Alternatives Considered"],
        ["LLM Generator", "Gemini 3.8 Flash\n(with 3.5-flash-lite fallback)", "Low-latency streaming, strong instruction-following for strict citations, and automatic fallback resilience during transient API load."],
        ["Embedding Model", "gemini-embedding-001\n(3072-dim)", "High-dimensional semantic representation with batch API support and dimension-consistent local fallback."],
        ["Vector Database", "ChromaDB\n(Persistent Local)", "Zero-infrastructure embedded vector DB with native metadata filtering and HNSW cosine indexing; avoids external Docker/cloud setup."],
        ["Sparse Search", "rank_bm25 (BM25Okapi)", "Fast, pure-Python inverted index for exact keyword/code matching without requiring an Elasticsearch/Lucene cluster."],
        ["Reranker", "FlashRank\n(TinyBERT ONNX)", "Ultra-lightweight (~3.2MB) local cross-encoder running on CPU/ONNX without heavy PyTorch or external Cohere API latency."],
        ["Document Parsers", "PyMuPDF, python-docx,\nopenpyxl, BS4", "PyMuPDF provides fast layout & table extraction over pypdf; openpyxl preserves multi-sheet Excel structure."],
        ["Backend & UI", "FastAPI + Vanilla JS\nLight-Mode UI", "Async NDJSON streaming via FastAPI; zero-build-step light-mode frontend for instant deployment and distraction-free verification."]
    ]

    t = Table(table_data, colWidths=[1.1*inch, 1.65*inch, 4.25*inch], repeatRows=1)
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, 0), 9),
        ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
        ("FONTSIZE", (0, 1), (-1, -1), 8.5),
        ("TEXTCOLOR", (0, 1), (-1, -1), SLATE_DARK),
        ("FONTNAME", (0, 1), (0, -1), "Helvetica-Bold"),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("GRID", (0, 0), (-1, -1), 0.5, BORDER_COLOR),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, ROW_ALT]),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
    ]))
    story.append(t)

    story.append(PageBreak())

    # 5. Engineering Tradeoffs Considered
    story.append(Paragraph("5. Engineering Tradeoffs Considered", h1_style))

    tradeoffs = [
        ("Latency vs. Retrieval Accuracy",
         "Adding conversational query rewriting, multi-query expansion, and cross-encoder reranking introduces ~400–900ms of pre-generation overhead compared to single-pass vector search. We mitigated this by using a lightweight local ONNX reranker (FlashRank) rather than a remote API reranker, and exposing sidebar toggles so users can disable multi-query or reranking for ultra-low-latency lookups."),
        ("Chunk Size & Overlap vs. Context Coherence",
         "Small chunks (350 chars) maximize embedding specificity, while large chunks (1,200 chars) preserve logical continuity. Using a Parent-Child index resolves this tradeoff at the cost of ~20% extra disk storage for the parent JSON store—a negligible price for eliminating fragmented answers."),
        ("Strict Grounding (Higher Refusal Rate) vs. Helpfulness",
         "Setting temperature to 0.1 and enforcing a strict refusal protocol means the model will refuse questions requiring outside world knowledge or extrapolations not explicitly written in the corpus. For enterprise compliance, finance, and legal workflows, precision and zero hallucination strictly outweigh conversational speculation."),
        ("Hosted API Models vs. Local Open-Source Models",
         "Using Gemini 3.8 Flash and gemini-embedding-001 delivers state-of-the-art reasoning and 3072-dim embeddings without requiring local GPUs. However, it introduces API rate-limit dependencies (mitigated via exponential backoff and automatic model fallback) and sends document text to an external API. Our modular EmbeddingEngine and LLMClient interfaces allow swapping in Ollama/vLLM for air-gapped deployments."),
        ("Embedded Vector Store vs. Distributed Vector DB",
         "ChromaDB's local persistent client eliminates operational complexity (no Kubernetes, Pinecone, or Qdrant server required). For single-node deployments up to ~100k chunks, ChromaDB + in-memory BM25 is sub-50ms. Scaling beyond millions of chunks would warrant migrating to Qdrant or pgvector.")
    ]

    for t_title, t_desc in tradeoffs:
        story.append(Paragraph(t_title, h2_style))
        story.append(Paragraph(t_desc, body_style))

    # 6. Known Limitations & Future Improvements
    story.append(Paragraph("6. Known Limitations & Future Improvements", h1_style))

    story.append(Paragraph("6.1 Known Limitations", h2_style))
    story.append(Paragraph("• <b>Scanned Image PDFs:</b> While the parser detects image-only PDF pages and logs a placeholder fallback, full OCR extraction requires an external Tesseract or cloud Vision OCR pass.", bullet_style))
    story.append(Paragraph("• <b>Complex Visual Charts & Diagrams:</b> Information embedded exclusively inside raster charts or architectural PNGs within PDFs is not extracted by text/table parsers.", bullet_style))
    story.append(Paragraph("• <b>BM25 Memory Footprint:</b> The in-memory rank_bm25 index loads tokenized corpus JSON on startup; corpora exceeding several hundred thousand chunks would benefit from disk-backed inverted indexing (e.g., Tantivy or SQLite FTS5).", bullet_style))

    story.append(Paragraph("6.2 Concrete Future Improvements", h2_style))
    story.append(Paragraph("• <b>Multimodal Vision Ingestion:</b> Route PDF page images containing charts/diagrams to Gemini Vision to generate searchable textual descriptions.", bullet_style))
    story.append(Paragraph("• <b>Automated RAGAS Evaluation Suite:</b> Integrate continuous benchmarking on golden Q&A datasets measuring Context Recall, Faithfulness, and Answer Relevancy.", bullet_style))
    story.append(Paragraph("• <b>GraphRAG Integration:</b> Extract entity-relationship knowledge graphs alongside vector chunks to answer global corpus-wide summarization queries.", bullet_style))

    doc.build(story, onFirstPage=header_footer, onLaterPages=header_footer)
    print(f"Successfully generated {output_path} ({os.path.getsize(output_path)} bytes)")

if __name__ == "__main__":
    build_pdf()
