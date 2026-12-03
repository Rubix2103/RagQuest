import os
import json
import random
import sqlite3
import requests
import fitz  # PyMuPDF
import docx
import openpyxl
from typing import List, Dict, Any

BASE_DIR = os.path.join("evaluation", "datasets")
SPLITS = ["dev", "val", "held_out"]

# Authoritative public-domain / open-license real-world URLs
REAL_WORLD_SOURCES = [
    {
        "doc_id": "tech_rfc9110_http",
        "filename": "rfc9110_http_semantics_excerpt.txt",
        "url": "https://www.rfc-editor.org/rfc/rfc9110.txt",
        "domain": "Technical Documentation",
        "license": "IETF Trust Legal Provisions",
        "max_bytes": 120000
    },
    {
        "doc_id": "tech_pep8_style",
        "filename": "python_pep8_style_guide.html",
        "url": "https://peps.python.org/pep-0008/",
        "domain": "Software Engineering",
        "license": "Public Domain / CC0",
        "max_bytes": 150000
    },
    {
        "doc_id": "sci_attention_paper",
        "filename": "arxiv_1706_03762_attention.html",
        "url": "https://arxiv.org/abs/1706.03762",
        "domain": "Scientific Research",
        "license": "arXiv Open Access",
        "max_bytes": 100000
    },
    {
        "doc_id": "legal_apache2_license",
        "filename": "apache_2_0_license.txt",
        "url": "https://www.apache.org/licenses/LICENSE-2.0.txt",
        "domain": "Legal & Licensing",
        "license": "Apache-2.0",
        "max_bytes": 50000
    },
    {
        "doc_id": "gov_nist_cybersecurity",
        "filename": "nist_csf_overview.html",
        "url": "https://www.nist.gov/cyberframework",
        "domain": "Government & Public Policy",
        "license": "US Government Public Domain",
        "max_bytes": 120000
    },
    {
        "doc_id": "health_who_hand_hygiene",
        "filename": "who_hand_hygiene_fact_sheet.html",
        "url": "https://www.who.int/news-room/fact-sheets/detail/antimicrobial-resistance",
        "domain": "Healthcare",
        "license": "WHO Open Access",
        "max_bytes": 120000
    },
    {
        "doc_id": "tech_rfc8259_json",
        "filename": "rfc8259_json_spec.txt",
        "url": "https://www.rfc-editor.org/rfc/rfc8259.txt",
        "domain": "Technical Documentation",
        "license": "IETF Trust Legal Provisions",
        "max_bytes": 80000
    },
    {
        "doc_id": "sci_arxiv_rag_paper",
        "filename": "arxiv_2005_11401_rag.pdf",
        "url": "https://arxiv.org/pdf/2005.11401.pdf",
        "domain": "Scientific Research",
        "license": "arXiv Open Access",
        "max_bytes": 2000000
    },
    {
        "doc_id": "legal_mit_gpl3",
        "filename": "gnu_gpl_v3.md",
        "url": "https://www.gnu.org/licenses/gpl-3.0.txt",
        "domain": "Legal & Licensing",
        "license": "GNU GPLv3",
        "max_bytes": 60000
    },
    {
        "doc_id": "gov_us_constitution",
        "filename": "us_constitution_bill_of_rights.txt",
        "url": "https://www.archives.gov/founding-docs/bill-of-rights-transcript",
        "domain": "Government & Public Policy",
        "license": "US Public Domain",
        "max_bytes": 100000
    }
]


def _make_pdf(path: str, title: str, pages: List[str]):
    doc = fitz.open()
    for idx, p_text in enumerate(pages):
        page = doc.new_page()
        y = 55
        if idx == 0:
            page.insert_text((50, y), title, fontsize=14)
            y += 28
        for line in p_text.split("\n"):
            if y > 750:
                page = doc.new_page()
                y = 55
            page.insert_text((50, y), line[:105], fontsize=10)
            y += 14
    doc.save(path)
    doc.close()


def _make_docx(path: str, title: str, sections: List[tuple]):
    d = docx.Document()
    d.add_heading(title, level=1)
    for heading, body, table_data in sections:
        d.add_heading(heading, level=2)
        for para in body:
            d.add_paragraph(para)
        if table_data:
            tbl = d.add_table(rows=len(table_data), cols=len(table_data[0]))
            for r_i, row in enumerate(table_data):
                for c_i, val in enumerate(row):
                    tbl.cell(r_i, c_i).text = str(val)
    d.save(path)


def _make_xlsx(path: str, sheets: Dict[str, List[List[Any]]]):
    wb = openpyxl.Workbook()
    first = True
    for name, rows in sheets.items():
        ws = wb.active if first else wb.create_sheet(title=name)
        ws.title = name
        first = False
        for r in rows:
            ws.append(r)
    wb.save(path)


def _make_sqlite(path: str):
    if os.path.exists(path):
        os.remove(path)
    conn = sqlite3.connect(path)
    cur = conn.cursor()
    cur.execute("""
        CREATE TABLE clinics (
            clinic_id TEXT PRIMARY KEY,
            city TEXT,
            tier TEXT,
            beds INTEGER,
            emergency_24h TEXT
        )
    """)
    clinics = [
        ("CLN-01", "Bengaluru", "Tertiary", 240, "YES"),
        ("CLN-02", "Pune", "Secondary", 110, "YES"),
        ("CLN-03", "Jaipur", "Primary", 35, "NO"),
        ("CLN-04", "Hyderabad", "Tertiary", 300, "YES"),
        ("CLN-05", "Kochi", "Secondary", 95, "NO"),
    ]
    cur.executemany("INSERT INTO clinics VALUES (?,?,?,?,?)", clinics)
    cur.execute("""
        CREATE TABLE lab_tariffs (
            test_code TEXT PRIMARY KEY,
            test_name TEXT,
            turnaround_hours INTEGER,
            fee_inr INTEGER,
            fasting_required TEXT
        )
    """)
    tariffs = [
        ("LAB-101", "Complete Blood Count", 4, 450, "NO"),
        ("LAB-102", "Lipid Profile", 12, 950, "YES"),
        ("LAB-103", "HbA1c Glycated Hemoglobin", 6, 650, "NO"),
        ("LAB-104", "Thyroid Panel (TSH, T3, T4)", 24, 1200, "NO"),
        ("LAB-105", "Liver Function Test", 8, 800, "YES"),
    ]
    cur.executemany("INSERT INTO lab_tariffs VALUES (?,?,?,?,?)", tariffs)
    conn.commit()
    conn.close()


def collect_all(seed: int = 42) -> List[Dict[str, Any]]:
    raw_dir = os.path.join(BASE_DIR, "pool")
    os.makedirs(raw_dir, exist_ok=True)
    manifest: List[Dict[str, Any]] = []

    # 1. Download real-world public documents
    headers = {"User-Agent": "RagQuest-Eval/1.0"}
    for src in REAL_WORLD_SOURCES:
        out_path = os.path.join(raw_dir, src["filename"])
        try:
            resp = requests.get(src["url"], headers=headers, timeout=15)
            if resp.status_code == 200 and len(resp.content) > 500:
                content = resp.content[:src["max_bytes"]] if src["filename"].endswith((".txt", ".md")) else resp.content
                with open(out_path, "wb") as f:
                    f.write(content)
                manifest.append({
                    "doc_id": src["doc_id"],
                    "filename": src["filename"],
                    "path": out_path,
                    "domain": src["domain"],
                    "format": os.path.splitext(src["filename"])[1].lstrip(".").upper(),
                    "source_type": "real_world",
                    "source_url": src["url"],
                    "license": src["license"],
                    "size_bytes": os.path.getsize(out_path)
                })
                print(f"[REAL] Downloaded {src['filename']} ({os.path.getsize(out_path)} bytes)")
            else:
                print(f"[SKIP] {src['url']} returned status {resp.status_code}")
        except Exception as e:
            print(f"[SKIP] {src['url']} error: {e}")

    # 2. Controlled multi-format documents across domains not covered by plain HTTP text
    controlled_docs = []

    # Academic Regulations (PDF with tables, thresholds, exceptions, footnotes)
    acad_pdf = os.path.join(raw_dir, "university_academic_regulations_2026.pdf")
    _make_pdf(acad_pdf, "Northbridge University — Undergraduate Academic Regulations 2026", [
        "1. Degree Credit & Attendance Requirements\n"
        "1.1 Minimum Credits: Students must complete 160 credits across 8 semesters.\n"
        "1.2 Attendance Policy: A minimum of 75% attendance is mandatory in every registered course.\n"
        "Exception: Students representing the university in national sports or hospitalized with a\n"
        "certified medical note may receive up to a 10% attendance waiver (minimum 65% required)\n"
        "with approval from the Dean of Academic Affairs.\n"
        "1.3 Grading Scale & CGPA Thresholds:\n"
        "Grade A+: 10 points (90-100%) | Grade A: 9 points (80-89%) | Grade B: 8 points (70-79%)\n"
        "Grade C: 7 points (60-69%) | Grade D: 6 points (50-59%) | Grade F: 0 points (<50%, Fail).\n"
        "Footnote 1: Audit courses (AU) carry 0 credits and are excluded from CGPA calculation.",
        "2. Academic Probation, Appeals & Re-evaluation\n"
        "2.1 Academic Probation: Any student whose SGPA falls below 5.00 in a semester is placed on\n"
        "Academic Probation for the following semester and capped at 18 credits.\n"
        "2.2 Termination: Two consecutive semesters below 5.00 CGPA result in academic dismissal,\n"
        "unless an appeal is filed within 14 calendar days of grade publication.\n"
        "2.3 Exam Re-evaluation: Answer scripts may be challenged within 7 working days by paying\n"
        "a fee of $25 per course (refunded if the grade increases by at least 1 letter grade)."
    ])
    controlled_docs.append(("acad_regulations_pdf", "university_academic_regulations_2026.pdf", acad_pdf, "Academic Regulations"))

    # Insurance Policy (DOCX with tables & exclusions)
    ins_docx = os.path.join(raw_dir, "aurora_health_shield_policy.docx")
    _make_docx(ins_docx, "Aurora Health Shield — Comprehensive Medical Insurance Policy v3.2", [
        ("1. Coverage Limits & Deductibles", [
            "The standard annual sum insured is $100,000 per individual or $250,000 per family floater.",
            "In-patient hospitalization requires a minimum stay of 24 consecutive hours, except for listed day-care procedures such as cataract surgery, dialysis, and chemotherapy.",
            "Pre-hospitalization medical expenses are covered up to 30 days prior to admission, and post-hospitalization expenses up to 60 days after discharge."
        ], [
            ["Plan Tier", "Annual Deductible", "Co-Pay (<60 yrs)", "Co-Pay (60+ yrs)", "Room Rent Cap"],
            ["Silver", "$1,000", "10%", "20%", "$250 / day"],
            ["Gold", "$500", "0%", "10%", "$500 / day"],
            ["Platinum", "$0", "0%", "0%", "No Cap (Single Private)"]
        ]),
        ("2. Waiting Periods & Exclusions", [
            "Initial Waiting Period: 30 days from policy inception for all non-accidental illnesses.",
            "Pre-Existing Diseases (PED): Covered after 24 months of continuous renewal.",
            "Exclusions: Cosmetic surgery, experimental stem-cell therapy, self-inflicted injuries, and dental implants (unless caused by an accident) are permanently excluded."
        ], None),
        ("3. Claims & Reimbursement Deadlines", [
            "Planned hospitalization must be intimated at least 48 hours prior to admission.",
            "Emergency hospitalization must be notified within 24 hours of admission.",
            "Reimbursement claim documents must be submitted within 15 days of hospital discharge."
        ], None)
    ])
    controlled_docs.append(("ins_health_docx", "aurora_health_shield_policy.docx", ins_docx, "Insurance Policies"))

    # Financial Annual Report (Multi-sheet XLSX)
    fin_xlsx = os.path.join(raw_dir, "veridian_fy2025_financials.xlsx")
    _make_xlsx(fin_xlsx, {
        "Income_Statement": [
            ["Line Item (USD Millions)", "FY2023", "FY2024", "FY2025", "YoY Change"],
            ["Total Revenue", 412.5, 489.0, 562.4, "+15.0%"],
            ["Cost of Goods Sold", 198.0, 224.9, 247.5, "+10.0%"],
            ["Gross Profit", 214.5, 264.1, 314.9, "+19.2%"],
            ["R&D Expenses", 62.0, 74.5, 89.2, "+19.7%"],
            ["Operating Income (EBIT)", 78.4, 98.2, 124.6, "+26.9%"],
            ["Net Income", 58.1, 74.0, 96.3, "+30.1%"]
        ],
        "Segment_Breakdown": [
            ["Business Segment", "FY2025 Revenue ($M)", "Operating Margin", "Headcount"],
            ["Cloud Platform", 310.2, "28.4%", 1420],
            ["Enterprise Security", 164.8, "21.0%", 680],
            ["Advisory Services", 87.4, "11.5%", 510]
        ],
        "Guidance_Notes": [
            ["Topic", "Details"],
            ["FY2026 Revenue Guidance", "$630M to $650M (12%-15.6% projected growth)"],
            ["Capital Expenditure Cap", "Capped at 8% of total revenue for FY2026"],
            ["Dividend Policy", "Quarterly cash dividend of $0.32 per share declared for Q1 FY2026"]
        ]
    })
    controlled_docs.append(("fin_veridian_xlsx", "veridian_fy2025_financials.xlsx", fin_xlsx, "Financial Reports"))

    # Legal Master Services Agreement (PDF)
    legal_pdf = os.path.join(raw_dir, "apex_cloud_msa_2026.pdf")
    _make_pdf(legal_pdf, "Master Services Agreement (MSA) — Apex Cloud Systems Inc.", [
        "1. Term and Termination\n"
        "1.1 Initial Term: This Agreement commences on the Effective Date for a period of 36 months.\n"
        "1.2 Auto-Renewal: Automatically renews for successive 12-month periods unless either party\n"
        "provides written notice of non-renewal at least 60 days prior to expiration.\n"
        "1.3 Termination for Cause: Either party may terminate upon 30 days written notice if a\n"
        "material breach remains uncured after the 30-day cure period.\n"
        "2. Limitation of Liability\n"
        "2.1 Liability Cap: Neither party's aggregate liability shall exceed the total fees paid\n"
        "by Customer in the 12 months preceding the claim.\n"
        "2.2 Carve-Outs (Exceptions): The liability cap in Section 2.1 does NOT apply to breaches\n"
        "of Confidentiality (Section 4), Intellectual Property indemnification, or gross negligence.",
        "3. Service Level Agreement (SLA) & Credits\n"
        "3.1 Uptime Guarantee: Apex guarantees 99.95% monthly uptime.\n"
        "3.2 Service Credits: 99.0% to <99.95% -> 10% credit; <99.0% -> 25% credit.\n"
        "Credit requests must be submitted within 15 business days of month-end.\n"
        "4. Confidentiality & Data Return\n"
        "Confidentiality obligations survive termination for 5 years. Upon termination, Apex shall\n"
        "export Customer Data within 14 days and permanently purge all copies within 45 days."
    ])
    controlled_docs.append(("legal_msa_pdf", "apex_cloud_msa_2026.pdf", legal_pdf, "Legal Agreements"))

    # Product Manual (JSONL)
    prod_jsonl = os.path.join(raw_dir, "thermosense_pro_manual.jsonl")
    records = [
        {"section": "1. Hardware Specs", "model": "ThermoSense Pro X4", "operating_temp_c": "-20 to +65", "battery_life_months": 36, "ip_rating": "IP67"},
        {"section": "2. Calibration", "interval_days": 180, "accuracy_c": "+/- 0.15C", "procedure": "Hold CAL button for 5 seconds until LED flashes amber."},
        {"section": "3. Error Codes", "code": "E-104", "meaning": "Sensor thermistor open circuit", "action": "Replace probe assembly; do not immerse connector."},
        {"section": "3. Error Codes", "code": "E-209", "meaning": "Low battery (<10% remaining)", "action": "Replace with 2x CR123A lithium cells within 7 days."},
        {"section": "4. Warranty", "duration_years": 2, "void_conditions": "Submersion deeper than 1 meter for >30 minutes or unauthorized firmware flashing."}
    ]
    with open(prod_jsonl, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    controlled_docs.append(("prod_manual_jsonl", "thermosense_pro_manual.jsonl", prod_jsonl, "Product Manuals"))

    # Healthcare Clinic SQLite DB
    health_db = os.path.join(raw_dir, "medcare_clinic_tariffs.db")
    _make_sqlite(health_db)
    controlled_docs.append(("health_clinic_db", "medcare_clinic_tariffs.db", health_db, "Healthcare"))

    # Business Operations CSV (Supply Chain / Inventory)
    biz_csv = os.path.join(raw_dir, "warehouse_sla_metrics.csv")
    with open(biz_csv, "w", encoding="utf-8") as f:
        f.write("warehouse_id,region,on_time_dispatch_pct,avg_pack_minutes,defect_rate_pct,manager\n")
        f.write("WH-NORTH,Delhi,98.4,14.2,0.4,Rohan Verma\n")
        f.write("WH-WEST,Mumbai,96.1,18.5,0.9,Priya Nair\n")
        f.write("WH-SOUTH,Chennai,99.1,11.8,0.2,Karthik Iyer\n")
        f.write("WH-EAST,Kolkata,94.5,22.0,1.3,Ananya Sen\n")
    controlled_docs.append(("biz_warehouse_csv", "warehouse_sla_metrics.csv", biz_csv, "Business Operations"))

    # Product Release Notes (Markdown)
    rel_md = os.path.join(raw_dir, "datastream_v5_release_notes.md")
    with open(rel_md, "w", encoding="utf-8") as f:
        f.write("# DataStream Engine v5.2 Release Notes\n\n"
                "## Breaking Changes\n"
                "- Deprecated TLS 1.1; minimum required protocol is now **TLS 1.3**.\n"
                "- Default connection pool size increased from `25` to `100`.\n\n"
                "## Performance Improvements\n"
                "- Query planner latency reduced by **38%** on partitioned Parquet tables.\n"
                "- Added zero-copy Arrow IPC streaming over gRPC.\n\n"
                "## Known Issues\n"
                "- Windows ARM64 builds do not yet support SIMD AVX-512 acceleration.\n")
    controlled_docs.append(("tech_release_md", "datastream_v5_release_notes.md", rel_md, "Software Engineering"))

    # Scanned Image-Only PDF (to test OCR generalization!)
    scanned_pdf = os.path.join(raw_dir, "scanned_safety_bulletin.pdf")
    tmp_doc = fitz.open()
    pg = tmp_doc.new_page()
    pg.insert_text((50, 70), "FACILITY SAFETY BULLETIN #2026-09", fontsize=14)
    pg.insert_text((50, 105), "1. Chemical Storage: All flammable solvents must be stored in yellow", fontsize=11)
    pg.insert_text((50, 125), "   NFPA-approved cabinets grounded to earth.", fontsize=11)
    pg.insert_text((50, 155), "2. Eye-Wash Stations: Must be inspected weekly every Monday at 09:00", fontsize=11)
    pg.insert_text((50, 175), "   and located within 10 seconds travel distance of hazard zones.", fontsize=11)
    pix = pg.get_pixmap(matrix=fitz.Matrix(2.0, 2.0))
    tmp_doc.close()
    img_pdf = fitz.open()
    img_pg = img_pdf.new_page(width=595, height=842)
    img_pg.insert_image(fitz.Rect(0, 0, 595, 842), stream=pix.tobytes("png"))
    img_pdf.save(scanned_pdf)
    img_pdf.close()
    controlled_docs.append(("safety_scanned_pdf", "scanned_safety_bulletin.pdf", scanned_pdf, "Government & Public Policy"))

    # Short JSON Config / Policy
    sec_json = os.path.join(raw_dir, "api_rate_limits.json")
    with open(sec_json, "w", encoding="utf-8") as f:
        json.dump([
            {"tier": "Free", "requests_per_min": 30, "daily_quota": 1000, "burst_limit": 5},
            {"tier": "Pro", "requests_per_min": 300, "daily_quota": 50000, "burst_limit": 40},
            {"tier": "Enterprise", "requests_per_min": 3000, "daily_quota": "Unlimited", "burst_limit": 250}
        ], f, indent=2)
    controlled_docs.append(("tech_ratelimit_json", "api_rate_limits.json", sec_json, "Technical Documentation"))

    # Business Travel & Expense Policy (DOCX)
    exp_docx = os.path.join(raw_dir, "global_travel_expense_policy.docx")
    _make_docx(exp_docx, "Global Corporate Travel & Expense Policy", [
        ("1. Daily Meal Allowances", [
            "Domestic travel meal per diem is capped at $65 per day; international travel is capped at $110 per day.",
            "Alcoholic beverages are non-reimbursable unless pre-approved by a Vice President for a client dinner."
        ], None),
        ("2. Airfare & Lodging", [
            "Economy class is mandatory for flights under 6 hours. Business class is permitted only for continuous flights exceeding 6 hours with Director approval.",
            "Receipts are mandatory for any single expense exceeding $25."
        ], None)
    ])
    controlled_docs.append(("biz_expense_docx", "global_travel_expense_policy.docx", exp_docx, "Business Operations"))

    # Financial Quarterly Summary (CSV)
    qtr_csv = os.path.join(raw_dir, "regional_sales_q3_2026.csv")
    with open(qtr_csv, "w", encoding="utf-8") as f:
        f.write("quarter,region,units_sold,revenue_usd,returns_pct\n")
        f.write("Q3-2026,North America,14200,2840000,1.8%\n")
        f.write("Q3-2026,Europe,9800,2156000,2.1%\n")
        f.write("Q3-2026,APAC,11500,1955000,1.2%\n")
        f.write("Q3-2026,LATAM,3400,612000,2.9%\n")
    controlled_docs.append(("fin_sales_csv", "regional_sales_q3_2026.csv", qtr_csv, "Financial Reports"))

    for doc_id, fname, path, domain in controlled_docs:
        manifest.append({
            "doc_id": doc_id,
            "filename": fname,
            "path": path,
            "domain": domain,
            "format": os.path.splitext(fname)[1].lstrip(".").upper(),
            "source_type": "synthetic_controlled",
            "source_url": "local://controlled_test_fixture",
            "license": "MIT / Evaluation Fixture",
            "size_bytes": os.path.getsize(path)
        })

    # 3. Deterministic 60% / 20% / 20% document-level split (seed=42)
    rng = random.Random(seed)
    indices = list(range(len(manifest)))
    rng.shuffle(indices)

    n_total = len(manifest)
    n_dev = int(round(n_total * 0.60))
    n_val = int(round(n_total * 0.20))

    for rank, idx in enumerate(indices):
        if rank < n_dev:
            split = "dev"
        elif rank < n_dev + n_val:
            split = "val"
        else:
            split = "held_out"
        manifest[idx]["split"] = split

    manifest_path = os.path.join("evaluation", "generalization_manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump({"seed": seed, "total_documents": n_total, "documents": manifest}, f, indent=2)

    print(f"\nSaved manifest ({n_total} docs) to {manifest_path}")
    for sp in SPLITS:
        sp_docs = [d for d in manifest if d["split"] == sp]
        print(f"  Split '{sp}': {len(sp_docs)} docs -> {[d['filename'] for d in sp_docs]}")
    return manifest


if __name__ == "__main__":
    collect_all(seed=42)
