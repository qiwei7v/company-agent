import os
import json
import glob
import hashlib
import numpy as np
from langchain_openai import OpenAIEmbeddings
from app.config import settings

STORE_FILE = "./data/vector_store.json"

embeddings_client = OpenAIEmbeddings(
    api_key=settings.EMBED_API_KEY,
    base_url=settings.EMBED_BASE_URL,
    model=settings.EMBED_MODEL,
)

def chunk_text(text: str, chunk_size: int = 400, overlap: int = 60) -> list[str]:
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end].strip())
        start += chunk_size - overlap
    return [c for c in chunks if c]

def _load_store() -> list[dict]:
    if not os.path.exists(STORE_FILE):
        return []
    with open(STORE_FILE, "r", encoding="utf-8") as f:
        return json.load(f)

def _save_store(records: list[dict]) -> None:
    os.makedirs(os.path.dirname(STORE_FILE), exist_ok=True)
    with open(STORE_FILE, "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False)

async def ingest_local_docs() -> int:
    """扫描 docs/ 目录下的 Markdown/TXT 文件并持久化向量到本地 JSON"""
    os.makedirs(settings.DOCS_DIR, exist_ok=True)
    files = glob.glob(os.path.join(settings.DOCS_DIR, "*.md")) + glob.glob(os.path.join(settings.DOCS_DIR, "*.txt"))

    if not files:
        sample_path = os.path.join(settings.DOCS_DIR, "研发与报销规范.md")
        with open(sample_path, "w", encoding="utf-8") as f:
            f.write(
                "# 公司研发与差旅报销规范（2026版）\n\n"
                "## 1. 差旅住宿标准\n"
                "一线城市（北京、上海、深圳、广州、东京）出差住宿上限为 650 元/晚；其他城市上限为 450 元/晚。\n\n"
                "## 2. 线上发布审批红线\n"
                "每周五下午 16:00 后禁止向生产环境发布非紧急变更；所有 AI Agent 涉及写数据库的操作必须经过人工二次确认。\n\n"
                "## 3. 远程办公申请\n"
                "正式员工每月享有 2 天无条件远程办公额度，需提前 24 小时在内部系统提交申请。\n"
            )
        files = [sample_path]

    records = []
    for file_path in files:
        filename = os.path.basename(file_path)
        with open(file_path, "r", encoding="utf-8") as f:
            content = f.read()

        chunks = chunk_text(content)
        if not chunks:
            continue

        vectors = await embeddings_client.aembed_documents(chunks)
        for i, (chunk, vec) in enumerate(zip(chunks, vectors)):
            records.append({
                "id": hashlib.md5(f"{filename}_{i}".encode()).hexdigest(),
                "source": filename,
                "snippet": chunk,
                "embedding": vec,
            })

    _save_store(records)
    return len(records)

async def search_knowledge_base(query: str, top_k: int = 3) -> list[dict]:
    """使用 NumPy 计算余弦相似度并返回带出处编号的原文片段"""
    records = _load_store()
    if not records:
        await ingest_local_docs()
        records = _load_store()
    if not records:
        return []

    q_vec = np.array(await embeddings_client.aembed_query(query), dtype=np.float32)
    q_norm = np.linalg.norm(q_vec) + 1e-10

    scored = []
    for rec in records:
        d_vec = np.array(rec["embedding"], dtype=np.float32)
        score = float(np.dot(q_vec, d_vec) / (q_norm * (np.linalg.norm(d_vec) + 1e-10)))
        if score >= 0.35:
            scored.append((score, rec))

    scored.sort(key=lambda x: x[0], reverse=True)

    citations = []
    for idx, (score, rec) in enumerate(scored[:top_k], start=1):
        citations.append({
            "ref_id": idx,
            "source": rec["source"],
            "score": round(score, 3),
            "snippet": rec["snippet"],
        })
    return citations