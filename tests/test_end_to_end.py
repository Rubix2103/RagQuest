import os
import shutil
import tempfile
import fitz
from api.rag_pipeline import AdvancedRAGPipeline
from api.config import settings

def create_sample_pdf_bytes() -> bytes:
    doc = fitz.open()
    page1 = doc.new_page()
    page1.insert_text((50, 72), "1. PROJECT APOLLO OVERVIEW\n\nProject Apollo is our flagship AI initiative launched in Q1 2025.\nIt achieved a 98.4% accuracy rate on benchmark evaluations and reduced compute costs by 32%.")
    page2 = doc.new_page()
    page2.insert_text((50, 72), "2. HARDWARE ARCHITECTURE\n\nThe Apollo cluster runs on 64 NVIDIA H100 GPUs interconnected via InfiniBand.\nTotal power draw is capped at 48 kW per rack.")
    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes

def run_e2e_tests():
    print("=== Starting End-to-End Advanced RAG Verification ===")
    
    # Use isolated temporary data directory for testing
    test_dir = tempfile.mkdtemp(prefix="rag_test_")
    settings.DATA_DIR = test_dir
    settings.CHROMA_DIR = os.path.join(test_dir, "chroma")
    settings.BM25_DIR = os.path.join(test_dir, "bm25")

    try:
        pipeline = AdvancedRAGPipeline()

        # 1. Test Multi-Format Ingestion (PDF + CSV + Markdown)
        print("\n[1/5] Testing Multi-Format Ingestion...")
        pdf_bytes = create_sample_pdf_bytes()
        meta_pdf = pipeline.ingest_file(pdf_bytes, "apollo_report.pdf")
        print(f"  - Ingested PDF: {meta_pdf['filename']} ({meta_pdf['num_child_chunks']} child chunks)")

        csv_bytes = b"Department,Q1_Spend_USD,Q2_Spend_USD,Lead\nEngineering,420000,485000,Alice Chen\nMarketing,150000,140000,Bob Ross\nResearch,310000,390000,Dr. Elena Vance\n"
        meta_csv = pipeline.ingest_file(csv_bytes, "budget_2025.csv")
        print(f"  - Ingested CSV: {meta_csv['filename']} ({meta_csv['num_child_chunks']} child chunks)")

        md_bytes = b"# Security Policy v2.1\n\nAll internal API keys must be rotated every 90 days.\nExternal contractors are strictly prohibited from accessing production databases without VPN and hardware MFA.\n"
        meta_md = pipeline.ingest_file(md_bytes, "security_policy.md")
        print(f"  - Ingested MD: {meta_md['filename']} ({meta_md['num_child_chunks']} child chunks)")

        docs = pipeline.list_documents()
        assert len(docs) == 3, f"Expected 3 documents, got {len(docs)}"
        print("  -> Ingestion & Registry PASSED.")

        # 2. Test Factual & Citation Grounded Query
        print("\n[2/5] Testing Factual Query & Citation Enforcement...")
        res1 = pipeline.answer_query("How many NVIDIA H100 GPUs does the Apollo cluster use and what is the power draw?")
        print(f"  Answer: {res1['answer']}")
        print(f"  Evaluation: {res1['evaluation']}")
        assert "64" in res1["answer"], "Expected 64 GPUs in answer"
        assert "48" in res1["answer"], "Expected 48 kW in answer"
        assert "apollo_report.pdf" in res1["answer"], "Expected inline citation to apollo_report.pdf"
        print("  -> Factual & Citation Test PASSED.")

        # 3. Test Analytical / Multi-Hop Query across CSV & PDF
        print("\n[3/5] Testing Comparative / Table Query...")
        res2 = pipeline.answer_query("Which department had the highest Q2 spend in USD, and who leads it?")
        print(f"  Answer: {res2['answer']}")
        assert "Engineering" in res2["answer"] and "485000" in res2["answer"].replace(",", ""), "Expected Engineering $485,000"
        assert "Alice Chen" in res2["answer"], "Expected Alice Chen"
        assert "budget_2025.csv" in res2["answer"], "Expected citation to budget_2025.csv"
        print("  -> Table & Analytical Query Test PASSED.")

        # 4. Test Conversational Follow-up Contextualization
        print("\n[4/5] Testing Conversational Follow-Up Contextualization...")
        history = [
            {"role": "user", "content": "Tell me about Project Apollo's accuracy rate."},
            {"role": "assistant", "content": "Project Apollo achieved a 98.4% accuracy rate on benchmark evaluations [apollo_report.pdf, p. 1]."}
        ]
        res3 = pipeline.answer_query("By how much did it reduce compute costs?", chat_history=history)
        print(f"  Standalone Rewritten Query: {res3['standalone_query']}")
        print(f"  Answer: {res3['answer']}")
        assert "32%" in res3["answer"], "Expected 32% compute cost reduction"
        print("  -> Conversational Contextualization PASSED.")

        # 5. Test Zero-Hallucination Refusal
        print("\n[5/5] Testing Anti-Hallucination Refusal...")
        res4 = pipeline.answer_query("What is the secret recipe for Coca-Cola and who won the 1998 World Cup?")
        print(f"  Answer: {res4['answer']}")
        assert "cannot find the answer to this in the provided documents" in res4["answer"].lower(), "Expected strict refusal message!"
        print("  -> Anti-Hallucination Refusal PASSED.")

        # 6. Test Document Deletion
        deleted = pipeline.delete_document("security_policy.md")
        assert deleted is True
        assert len(pipeline.list_documents()) == 2
        print("\n  -> Document Deletion PASSED.")

        print("\nALL END-TO-END TESTS PASSED SUCCESSFULLY!")

    finally:
        shutil.rmtree(test_dir, ignore_errors=True)

if __name__ == "__main__":
    run_e2e_tests()
