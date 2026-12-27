"""混合检索 + Rerank + 引用溯源 + 置信度拒答（单文件基线实现）。

在 mini_rag 基础上加四件生产级能力：
1. BM25 关键词检索（解决 CVE 编号这类精确匹配）
2. RRF 融合向量与 BM25 结果
3. Rerank 重排序 + 引用溯源
4. 置信度阈值拒答

运行：uv add openai python-dotenv numpy rank-bm25
"""

import os

import numpy as np
from dotenv import load_dotenv
from openai import OpenAI
from rank_bm25 import BM25Okapi

load_dotenv()
client = OpenAI(
    api_key=os.getenv("LLM_API_KEY"),
    base_url=os.getenv("LLM_BASE_URL", "https://api.openai.com/v1"),
)
EMBED_MODEL = os.getenv("EMBED_MODEL", "text-embedding-3-small")
LLM_MODEL = os.getenv("LLM_MODEL", "gpt-4o-mini")
RRF_K = 60          # RRF 常数，经验值 60
SCORE_THRESHOLD = 0.35  # 置信度阈值，需按评测集调


def embed(texts: list[str]) -> np.ndarray:
    resp = client.embeddings.create(model=EMBED_MODEL, input=texts)
    return np.array([i.embedding for i in resp.data], dtype=np.float32)


def build_index(docs: list[dict]):
    """docs: [{"id": ..., "text": ..., "metadata": {...}}]"""
    chunks = [d["text"] for d in docs]
    vectors = embed(chunks)
    vectors = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
    tokenized = [list(c) for c in chunks]  # 中文简化处理；生产用 jieba
    bm25 = BM25Okapi(tokenized)
    return chunks, vectors, bm25


def rrf_fuse(vec_ranks: list[int], bm25_ranks: list[int], k: int = RRF_K):
    """RRF: score = sum(1 / (k + rank))。用排名融合而非分数，避免量纲问题。"""
    scores = {}
    for rank, idx in enumerate(vec_ranks, start=1):
        scores[idx] = scores.get(idx, 0) + 1 / (k + rank)
    for rank, idx in enumerate(bm25_ranks, start=1):
        scores[idx] = scores.get(idx, 0) + 1 / (k + rank)
    return sorted(scores, key=lambda i: -scores[i])


def retrieve(question: str, chunks, vectors, bm25, top_k: int = 10):
    q_vec = embed([question])[0]
    q_vec = q_vec / np.linalg.norm(q_vec)
    vec_scores = vectors @ q_vec
    vec_ranks = np.argsort(-vec_scores)[:top_k].tolist()

    bm25_scores = bm25.get_scores(list(question))
    bm25_ranks = np.argsort(-bm25_scores)[:top_k].tolist()

    fused = rrf_fuse(vec_ranks, bm25_ranks)
    return fused[:5], vec_scores, bm25_scores


def rerank(question: str, chunks, candidates: list[int], top_n: int = 3):
    """用 LLM 做 reranker（教学版）。

    生产环境请换成 bge-reranker 本地 cross-encoder，成本和延迟都更好。
    """
    if not candidates:
        return []
    numbered = "\n".join(
        f"[{i}] {chunks[idx][:200]}" for i, idx in enumerate(candidates)
    )
    resp = client.chat.completions.create(
        model=LLM_MODEL,
        messages=[
            {
                "role": "system",
                "content": f"对候选段落与问题的相关性排序，只输出最相关的 {top_n} 个编号，用逗号分隔，不要其他内容。",
            },
            {"role": "user", "content": f"问题：{question}\n\n候选段落：\n{numbered}"},
        ],
        temperature=0,
    )
    try:
        picked = [int(x.strip()) for x in resp.choices[0].message.content.split(",")]
        return [candidates[i] for i in picked if 0 <= i < len(candidates)][:top_n]
    except (ValueError, AttributeError):
        return candidates[:top_n]


def answer(question: str, context: str, sources: list[str]) -> str:
    resp = client.chat.completions.create(
        model=LLM_MODEL,
        messages=[
            {
                "role": "system",
                "content": (
                    "只基于给定上下文回答，在关键句后标注来源编号如 [CVE-2024-12345]。"
                    "上下文没有的信息就说'知识库中没有相关信息'。"
                ),
            },
            {"role": "user", "content": f"上下文：\n{context}\n\n问题：{question}"},
        ],
        temperature=0,
    )
    return resp.choices[0].message.content


if __name__ == "__main__":
    docs = [
        {
            "id": "CVE-2024-12345",
            "text": "CVE-2024-12345 是高危远程代码执行漏洞，影响 Windows Server 2019 和 2022，无需认证即可利用。",
        },
        {
            "id": "CVE-2024-54321",
            "text": "CVE-2024-54321 是中危信息泄露漏洞，影响 Linux Kernel 5.10 至 5.15，本地攻击者可读内核内存。",
        },
        {
            "id": "RAG-BASICS",
            "text": "RAG 通过检索外部知识并注入上下文，让模型回答专有领域问题，减少幻觉。",
        },
    ]
    chunks, vectors, bm25 = build_index(docs)

    for question in [
        "CVE-2024-12345 影响什么系统？",
        "RAG 的作用是什么？",
        "CVE-2099-99999 怎么修？",  # 应拒答
    ]:
        candidates, vec_scores, bm25_scores = retrieve(question, chunks, vectors, bm25)
        selected = rerank(question, chunks, candidates)

        # 简化的置信度判断：用最高向量分数
        max_score = float(max(vec_scores))
        print(f"\n问题: {question}")
        print(f"候选: {candidates} | Rerank 后: {selected} | 最高向量分: {max_score:.3f}")

        if max_score < SCORE_THRESHOLD:
            print("回答: 知识库中没有相关信息（置信度不足，已拒答）")
            continue

        context = "\n---\n".join(f"[{docs[i]['id']}] {chunks[i]}" for i in selected)
        print(f"回答: {answer(question, context, [docs[i]['id'] for i in selected])}")

    # TODO：把阈值用评测集标定，记录拒答准确率
