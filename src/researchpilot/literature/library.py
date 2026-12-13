"""PDF 共用缓存，Chroma 按项目隔离。所有路径都由程序生成。"""
from contextvars import ContextVar
import hashlib
import json
import re
import time
from functools import lru_cache
from pathlib import Path
from urllib.request import Request, urlopen

DATA = Path(__file__).resolve().parents[3] / "data"
PROJECT = ContextVar("project", default="default")
_last_download = 0.0


def validate_id(paper):
    if not re.fullmatch(r"\d{4}\.\d{4,5}(?:v[1-9]\d*)?", paper):
        raise ValueError("请提供数字格式的 arXiv ID，建议包含版本号")
    return paper


def collection_name(project):
    if not re.fullmatch(r"[\w-]{1,64}", project):
        raise ValueError("项目名限 1–64 个字母、数字、汉字、下划线或连字符")
    return "papers_" + hashlib.sha256(project.encode()).hexdigest()[:24]


def pages(paper):
    global _last_download
    from pypdf import PdfReader

    validate_id(paper)
    pdf = DATA / "papers" / f"{paper}.pdf"
    cache = DATA / "parsed" / f"{paper}.json"
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))
    if not pdf.exists():
        time.sleep(max(0, 3.2 - (time.monotonic() - _last_download)))
        _last_download = time.monotonic()
        req = Request(f"https://arxiv.org/pdf/{paper}", headers={"User-Agent": "ResearchPilot/0.1"})
        with urlopen(req, timeout=30) as response:
            raw = response.read(25_000_001)
        if len(raw) > 25_000_000 or not raw.startswith(b"%PDF"):
            raise ValueError("响应不是 PDF 或超过 25 MB")
        pdf.parent.mkdir(parents=True, exist_ok=True)
        pdf.write_bytes(raw)
    reader = PdfReader(pdf)
    if len(reader.pages) > 100:
        raise ValueError("仅处理不超过 100 页的论文")
    texts = [" ".join((page.extract_text() or "").split()) for page in reader.pages]
    if not any(texts):
        raise ValueError("未提取到正文，扫描件需要 OCR")
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(texts, ensure_ascii=False), encoding="utf-8")
    return texts


def chunks(texts, size=512):
    """按页切分，单位为以空格分隔的词，保留约 1/8 重叠。"""
    for page, text in enumerate(texts, 1):
        words = text.split()
        for start in range(0, len(words), size - size // 8):
            yield page, start, " ".join(words[start:start + size])
            if start + size >= len(words):
                break


@lru_cache(maxsize=1)
def database():
    import chromadb
    from chromadb.config import Settings
    return chromadb.PersistentClient(path=str(DATA / "chroma_db"),
                                     settings=Settings(anonymized_telemetry=False))


def collection(project):
    name = collection_name(project)
    return database().get_or_create_collection(name, metadata={"project": project, "hnsw:space": "cosine"},
                                                embedding_function=None)


@lru_cache(maxsize=1)
def encoder():
    from chromadb.utils.embedding_functions import DefaultEmbeddingFunction
    return DefaultEmbeddingFunction()


def vectors(texts):
    """长块拆短后平均池化，避免只编码开头。"""
    import numpy as np
    pieces, spans = [], []
    for text in texts:
        start = len(pieces)
        words = text.split()
        pieces.extend(" ".join(words[i:i+96]) for i in range(0, len(words), 96))
        spans.append((start, len(pieces)))
    encoded = np.asarray(encoder()(pieces))
    matrix = np.asarray([encoded[a:b].mean(axis=0) for a, b in spans])
    return matrix / np.maximum(np.linalg.norm(matrix, axis=1, keepdims=True), 1e-9)


def catalog(project):
    rows = collection(project).get(include=["metadatas"])["metadatas"]
    return sorted({m["paper"]: m["status"] for m in rows}.items())


def archive(project, paper, restore=False):
    store = collection(project)
    ids = store.get(where={"paper": validate_id(paper)}, include=[])["ids"]
    if not ids:
        raise ValueError("该论文尚未入库")
    status = "active" if restore else "archived"
    store.update(ids=ids, metadatas=[{"status": status} for _ in ids])
    return status


def index(project, paper):
    validate_id(paper)
    store = collection(project)
    status = dict(catalog(project)).get(paper)
    if status:
        return {"paper": paper, "status": status, "existing": True}
    texts = pages(paper)
    parts = list(chunks(texts))
    docs = [part[2] for part in parts]
    store.upsert(ids=[f"{paper}:{p}:{s}" for p, s, _ in parts], documents=docs,
                 embeddings=vectors(docs).tolist(),
                 metadatas=[{"paper": paper, "page": p, "status": "active"} for p, _, _ in parts])
    return {"paper": paper, "pages": len(texts), "chunks": len(parts)}


def retrieve(project, query, k=5, paper=None):
    if not query.strip():
        raise ValueError("查询内容不能为空")
    store = collection(project)
    where = {"status": "active"}
    if paper:
        where = {"$and": [where, {"paper": validate_id(paper)}]}
    count = len(store.get(where=where, include=[])["ids"])
    if not count:
        return []
    hits = store.query(query_embeddings=vectors([query]).tolist(), n_results=min(count, k),
                       where=where, include=["documents", "metadatas"])
    return [{"ref": ref, "paper": m["paper"], "page": m["page"], "text": doc}
            for ref, m, doc in zip(hits["ids"][0], hits["metadatas"][0], hits["documents"][0])]
