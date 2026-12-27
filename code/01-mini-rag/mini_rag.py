"""最小可用 RAG 基线 —— 解析 → 分块 → Embedding → 检索 → 生成。

最小可行闭环：后续的混合检索、Rerank、评测都在这个骨架上逐步扩展。

运行：
    uv add openai python-dotenv numpy
    uv run python mini_rag.py
"""

import os

import numpy as np
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI(
    api_key=os.getenv("LLM_API_KEY"),
    base_url=os.getenv("LLM_BASE_URL", "https://api.openai.com/v1"),
)
EMBED_MODEL = os.getenv("EMBED_MODEL", "text-embedding-3-small")
LLM_MODEL = os.getenv("LLM_MODEL", "gpt-4o-mini")


def embed(texts: list[str]) -> np.ndarray:
    resp = client.embeddings.create(model=EMBED_MODEL, input=texts)
    return np.array([item.embedding for item in resp.data], dtype=np.float32)


def split(text: str, chunk_size: int = 300, overlap: int = 50) -> list[str]:
    """最简单的递归字符分块。生产环境用 RecursiveCharacterTextSplitter。"""
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start = end - overlap
    return chunks


def build_index(documents: list[str]):
    chunks, sources = [], []
    for doc_id, doc in enumerate(documents):
        for chunk in split(doc):
            chunks.append(chunk)
            sources.append(doc_id)
    vectors = embed(chunks)
    vectors = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
    return chunks, sources, vectors


def retrieve(question: str, chunks, vectors, top_k: int = 3):
    q_vec = embed([question])[0]
    q_vec = q_vec / np.linalg.norm(q_vec)
    scores = vectors @ q_vec
    indices = np.argsort(-scores)[:top_k]
    return [(chunks[i], float(scores[i])) for i in indices]


def answer(question: str, context: str) -> str:
    resp = client.chat.completions.create(
        model=LLM_MODEL,
        messages=[
            {
                "role": "system",
                "content": "只基于给定上下文回答问题。上下文没有的信息就说'知识库中没有相关信息'。",
            },
            {"role": "user", "content": f"上下文：\n{context}\n\n问题：{question}"},
        ],
        temperature=0,
    )
    return resp.choices[0].message.content


if __name__ == "__main__":
    docs = [
        "CVE-2024-12345 是一个高危远程代码执行漏洞，影响 Windows Server 2019 和 2022。攻击者无需认证即可利用。建议立即安装 KB5001234 补丁。",
        "CVE-2024-54321 是一个中危信息泄露漏洞，影响 Linux Kernel 5.10 至 5.15 版本。本地攻击者可读取内核内存中的敏感信息。",
        "RAG（检索增强生成）通过从外部知识库检索相关内容并注入上下文，让语言模型能够回答专有领域问题并减少幻觉。",
    ]
    chunks, sources, vectors = build_index(docs)
    print(f"索引完成：{len(chunks)} 个块\n")

    for question in [
        "CVE-2024-12345 影响哪些系统？",
        "RAG 是什么？",
        "CVE-2099-99999 的详情是什么？",  # 拒答测试
    ]:
        results = retrieve(question, chunks, vectors)
        context = "\n---\n".join(c for c, _ in results)
        print(f"问题: {question}")
        print(f"检索分数: {[round(s, 3) for _, s in results]}")
        print(f"回答: {answer(question, context)}\n")

    # 后续：把 InMemory 换成 pgvector / Qdrant
    # 后续：加入 BM25 混合检索
    # 后续：加入 Rerank 和引用溯源
    # 后续：用 RAGAS 评测
