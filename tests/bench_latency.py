import os, time, logging, fitz, tempfile, shutil
logging.disable(logging.WARNING)
os.environ['LLM_MODEL'] = 'gemini-3.5-flash-lite'
from api.rag_pipeline import AdvancedRAGPipeline
from api.config import settings

data_dir = tempfile.mkdtemp()
settings.DATA_DIR = data_dir; settings.CHROMA_DIR = data_dir+'/chroma'; settings.BM25_DIR = data_dir+'/bm25'

p = AdvancedRAGPipeline()
doc = fitz.open(); pg = doc.new_page()
pg.insert_text((50,72),'Project Apollo uses 64 NVIDIA H100 GPUs and achieves 98.4% accuracy on benchmarks, reducing compute costs by 32%.')
b = doc.tobytes(); doc.close()
p.ingest_file(b, 'test.pdf')

queries = [
    'How many GPUs does Apollo use?',
    'What accuracy did Apollo achieve?',
    'What is the secret recipe for Coca-Cola?'
]
for q in queries:
    t0 = time.time()
    r = p.answer_query(q, use_multi_query=False)
    lat = round(time.time()-t0, 2)
    answer = r["answer"][:90]
    print(f'Q: {q}')
    print(f'A: {answer}')
    print(f'Latency: {lat}s\n')
shutil.rmtree(data_dir, ignore_errors=True)
