"""阶段二 · 向量库（pgvector / Qdrant）+ BM25 + RRF 混合检索实验。

环境说明（无 Docker）：
- pgvector：用 pgserver 包自带的 PostgreSQL 16.2 + pgvector 0.6.2（真实 SQL）
  数据目录必须放纯英文路径，否则 postmaster.pid 读取出错
- Qdrant：qdrant-client 本地嵌入式模式（:memory:），API 与连服务一致
- 语料 / 评测集 / 分块沿用 阶段一（结构切 88 块 + 元数据）

运行：
    python -X utf8 w5_vector_lab.py
输出：
    w5_out.txt（UTF-8）
"""

from __future__ import annotations

import csv
import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

import os

from dotenv import load_dotenv

load_dotenv()

import jieba
import numpy as np
from openai import OpenAI
from rank_bm25 import BM25Okapi

jieba.setLogLevel(20)

# ---------------------------------------------------------------------------
# 0) 路径 / 常量
# ---------------------------------------------------------------------------
BASE = Path(__file__).resolve().parent
RAG_ROOT = BASE.parents[1]
DOCS_DIR = RAG_ROOT / "data" / "docs"
EVAL_CSV = RAG_ROOT / "data" / "eval_questions.csv"
OUT_TXT = BASE / "w5_out.txt"
CACHE_FILE = BASE / ".embed_cache.json"
PGDATA = os.environ.get("RAG_PGDATA", str(Path(__file__).resolve().parents[2] / ".pgdata" / "rag"))
EMBED_BASE_URL = os.environ.get("EMBED_BASE_URL", "http://127.0.0.1:11434/v1")
EMBED_MODEL = "bge-m3"
EMBED_DIM = 1024
TOP_K = 20      # 每路召回数量
RRF_K = 60


class Tee:
    def __init__(self, path: Path):
        self.f = open(path, "w", encoding="utf-8")

    def __call__(self, s: str = "") -> None:
        print(s)
        self.f.write(s + "\n")

    def close(self) -> None:
        self.f.close()


client = OpenAI(api_key="ollama", base_url=EMBED_BASE_URL, timeout=120.0)


# ---------------------------------------------------------------------------
# 1) 语料：解析 + 结构分块（与 阶段一同口径：按 ## 切，过短节并入上一节）
# ---------------------------------------------------------------------------
@dataclass
class Chunk:
    id: int
    doc_id: str
    section: str
    text: str
    meta: dict = field(default_factory=dict)


def _structure(text: str) -> list[tuple[str, str]]:
    parts = [p.strip() for p in re.split(r"\n(?=## )", text) if p.strip()]
    out: list[tuple[str, str]] = []
    for p in parts:
        m = re.match(r"##\s*(.+)", p)
        out.append((m.group(1).strip() if m else "概述", p))
    merged: list[tuple[str, str]] = []
    for title, body in out:
        if merged and len(body) < 40:
            merged[-1] = (merged[-1][0], merged[-1][1] + "\n" + body)
        else:
            merged.append((title, body))
    return merged


def load_chunks() -> list[Chunk]:
    chunks: list[Chunk] = []
    for p in sorted(DOCS_DIR.glob("*.md")):
        text = p.read_text(encoding="utf-8")
        if p.name.startswith("vuln_"):
            cve = p.stem.split("_", 1)[1]
            doc_id = cve
            m = re.search(r"CNNVD 等级：(\S+)", text)
            severity = m.group(1) if m else ""
        else:
            cve, doc_id, severity = "", "RAG-BASICS", ""
        for sec_title, sec_text in _structure(text):
            chunks.append(
                Chunk(
                    id=len(chunks),
                    doc_id=doc_id,
                    section=sec_title,
                    text=sec_text,
                    meta={"doc_id": doc_id, "cve": cve, "severity": severity, "source_file": p.name},
                )
            )
    return chunks


# ---------------------------------------------------------------------------
# 2) Embedding（本地缓存 + L2 归一化）
# ---------------------------------------------------------------------------
_cache: dict[str, list[float]] = json.loads(CACHE_FILE.read_text(encoding="utf-8")) if CACHE_FILE.exists() else {}


def embed_texts(texts: list[str], batch: int = 16) -> np.ndarray:
    todo = [t for t in texts if t not in _cache]
    for i in range(0, len(todo), batch):
        part = todo[i : i + batch]
        resp = client.embeddings.create(model=EMBED_MODEL, input=part)
        for t, item in zip(part, resp.data):
            _cache[t] = item.embedding
    if todo:
        CACHE_FILE.write_text(json.dumps(_cache), encoding="utf-8")
    arr = np.array([_cache[t] for t in texts], dtype=np.float32)
    arr /= np.linalg.norm(arr, axis=1, keepdims=True) + 1e-12
    return arr


def vec_literal(v: np.ndarray) -> str:
    return "[" + ",".join(f"{x:.6f}" for x in v.tolist()) + "]"


# ---------------------------------------------------------------------------
# 3) 评测集
# ---------------------------------------------------------------------------
def load_queries() -> list[dict]:
    rows = []
    with open(EVAL_CSV, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            rel = [s.strip() for s in (r["relevant_source"] or "").split("||") if s.strip()]
            rows.append({"question": r["question"], "ground_truth": r["ground_truth"], "rel": rel, "type": r["type"]})
    return rows


def metrics(rank_ids: list[int], chunks: list[Chunk], rel: list[str], k: int = 3) -> tuple[float, float, float]:
    """返回 (hit@1, hit@3, rr)；rank_ids 是块 id 排序（已按分数降序）。"""
    docs = [chunks[i].doc_id for i in rank_ids[:k]]
    hit1 = 1.0 if docs and docs[0] in rel else 0.0
    hit3 = 1.0 if any(d in rel for d in docs) else 0.0
    rr = 0.0
    for r, d in enumerate(docs, start=1):
        if d in rel:
            rr = 1.0 / r
            break
    return hit1, hit3, rr


# ---------------------------------------------------------------------------
# 4) BM25（jieba 分词 + CVE 编号整体保留）
# ---------------------------------------------------------------------------
CVE_RE = re.compile(r"[A-Za-z]+-\d{4}-\d{4,5}")
PUNCT_RE = re.compile(r"[\s\W_]+", re.UNICODE)


def tokenize(text: str) -> list[str]:
    """BM25 分词：CVE 编号整体保留、其余小写 jieba 分词。
    关键点：jieba 会把 CVE-2024-10012 切碎，必须先把编号抠出来。"""
    ids = [m.lower() for m in CVE_RE.findall(text)]
    rest = CVE_RE.sub(" ", text)
    words = [w.strip().lower() for w in jieba.lcut(rest) if w.strip() and not PUNCT_RE.fullmatch(w)]
    return ids + [w for w in words if w]


# ---------------------------------------------------------------------------
# 5) RRF 融合
# ---------------------------------------------------------------------------
def rrf(rank_lists: list[list[int]], k: int = RRF_K, top_n: int = 20) -> list[int]:
    """rank_lists: 每路检索的块 id 排序（降序）。score = Σ 1/(k + rank)。"""
    score: dict[int, float] = {}
    for lst in rank_lists:
        for rank, cid in enumerate(lst, start=1):
            score[cid] = score.get(cid, 0.0) + 1.0 / (k + rank)
    return [cid for cid, _ in sorted(score.items(), key=lambda kv: -kv[1])[:top_n]]


def main() -> None:
    out = Tee(OUT_TXT)
    out("=" * 92)
    out("阶段二 · 向量库（pgvector / Qdrant）+ BM25 + RRF 混合检索（语料 20 篇，评测集 30 条，bge-m3 1024d）")
    out("=" * 92)

    # ---------------- [1] 语料 + 向量 ----------------
    chunks = load_chunks()
    sev_cnt: dict[str, int] = {}
    for c in chunks:
        sev_cnt[c.meta["severity"]] = sev_cnt.get(c.meta["severity"], 0) + 1
    out(f"\n[1] 语料：20 篇 → {len(chunks)} 块（按 ## 结构切），均长 "
        f"{np.mean([len(c.text) for c in chunks]):.0f} 字，元数据：doc_id / cve / severity / section")
    C = embed_texts([c.text for c in chunks])

    # ---------------- [2] pgvector ----------------
    import pgserver
    import psycopg

    out("\n[2] pgvector（pgserver 自带 PostgreSQL 16.2 + pgvector 0.6.2，真实 SQL）")
    t0 = time.time()
    srv = pgserver.get_server(PGDATA, cleanup_mode="stop")
    out(f"    启动：{time.time() - t0:.1f}s ｜ uri {srv.get_uri().split('@')[1]}")

    with psycopg.connect(srv.get_uri(), autocommit=True) as conn:
        conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        ver = conn.execute("select extversion from pg_extension where extname='vector'").fetchone()[0]
        out(f"    PostgreSQL {conn.execute('show server_version').fetchone()[0]} / pgvector {ver}")
        conn.execute("DROP TABLE IF EXISTS chunks")
        conn.execute(
            """
            CREATE TABLE chunks (
                id serial PRIMARY KEY,
                doc_id text NOT NULL,
                section text,
                severity text,
                cve text,
                source_file text,
                content text NOT NULL,
                embedding vector(1024) NOT NULL
            )
            """
        )
        rows = [
            (c.id, c.doc_id, c.section, c.meta["severity"], c.meta["cve"], c.meta["source_file"], c.text,
             vec_literal(C[c.id]))
            for c in chunks
        ]
        t0 = time.time()
        with conn.cursor() as cur:
            cur.executemany(
                "INSERT INTO chunks (id, doc_id, section, severity, cve, source_file, content, embedding) "
                "VALUES (%s,%s,%s,%s,%s,%s,%s,%s::vector)",
                rows,
            )
        out(f"    建表 + 插入 {len(rows)} 块：{time.time() - t0:.2f}s")
        t0 = time.time()
        conn.execute(
            "CREATE INDEX idx_chunks_embedding ON chunks USING hnsw (embedding vector_cosine_ops) "
            "WITH (m = 16, ef_construction = 64)"
        )
        conn.execute("CREATE INDEX idx_chunks_severity ON chunks (severity)")
        out(f"    建 HNSW 索引（vector_cosine_ops, m=16, ef_construction=64）+ severity btree：{time.time() - t0:.2f}s")

        # 相似度查询示例
        q0 = "高危漏洞应该怎么处理？"
        qv0 = embed_texts([q0])[0]
        sql = """
            SELECT id, doc_id, section, severity, 1 - (embedding <=> %s::vector) AS sim
            FROM chunks ORDER BY embedding <=> %s::vector LIMIT 5
        """
        out(f"    相似度查询：{q0!r}  （ORDER BY embedding <=> q::vector）")
        for cid, doc_id, sec, sev, sim in conn.execute(sql, (vec_literal(qv0), vec_literal(qv0))).fetchall():
            out(f"      id={cid:3d} {doc_id:16s} {sev or '-':3s} sim={sim:.4f}  节={sec[:18]}")

        # EXPLAIN：小表走 seq scan，强制关掉看 HNSW 是否可用
        plan = [r[0] for r in conn.execute("EXPLAIN ANALYZE " + sql, (vec_literal(qv0), vec_literal(qv0))).fetchall()]
        out("    EXPLAIN（默认）：")
        for line in plan:
            s = line.strip()
            out("      " + (s[:110] + " …" if len(s) > 110 else s))
        conn.execute("SET enable_seqscan = off")
        plan2 = [r[0] for r in conn.execute("EXPLAIN ANALYZE " + sql, (vec_literal(qv0), vec_literal(qv0))).fetchall()]
        out("    EXPLAIN（enable_seqscan=off，强制让规划器用 HNSW）：")
        for line in plan2:
            s = line.strip()
            out("      " + (s[:110] + " …" if len(s) > 110 else s))
        conn.execute("SET enable_seqscan = on")

        # 元数据过滤（pgvector 的强项：WHERE 直接写在 SQL 里）
        sql_f = """
            SELECT doc_id, severity, 1 - (embedding <=> %s::vector) AS sim
            FROM chunks WHERE severity = %s ORDER BY embedding <=> %s::vector LIMIT 3
        """
        qf = "有哪些高危漏洞？"
        qvf = embed_texts([qf])[0]
        out(f"    过滤查询：{qf!r} WHERE severity='高危'（只在 24 块里找）")
        for doc_id, sev, sim in conn.execute(sql_f, (vec_literal(qvf), "高危", vec_literal(qvf))).fetchall():
            out(f"      {doc_id:16s} {sev:3s} sim={sim:.4f}")

        # 逐查询取回 top20 块 id（向量路 baseline 就用 pgvector 的排序）
        sql_vec = """
            SELECT id FROM chunks ORDER BY embedding <=> %s::vector LIMIT %s
        """
        queries = load_queries()
        qvecs = embed_texts([q["question"] for q in queries])

        t0 = time.time()
        vec_ranks: list[list[int]] = []
        for qv in qvecs:
            vec_ranks.append([r[0] for r in conn.execute(sql_vec, (vec_literal(qv), TOP_K)).fetchall()])
        pg_ms = (time.time() - t0) * 1000 / len(queries)
        out(f"    30 条查询向量检索（top{TOP_K}）平均 {pg_ms:.1f} ms/条")

    # ---------------- [3] Qdrant ----------------
    from qdrant_client import QdrantClient, models

    out("\n[3] Qdrant（qdrant-client 本地嵌入式模式 :memory:，无 Docker）")
    qc = QdrantClient(location=":memory:")
    coll = "cnnvd_chunks"
    t0 = time.time()
    qc.create_collection(
        collection_name=coll,
        vectors_config=models.VectorParams(size=EMBED_DIM, distance=models.Distance.COSINE),
    )
    qc.upsert(
        collection_name=coll,
        points=[
            models.PointStruct(
                id=c.id,
                vector=C[c.id].tolist(),
                payload={
                    "doc_id": c.doc_id, "section": c.section, "severity": c.meta["severity"],
                    "cve": c.meta["cve"], "source_file": c.meta["source_file"], "text": c.text,
                },
            )
            for c in chunks
        ],
    )
    qc.create_payload_index(collection_name=coll, field_name="severity", field_schema="keyword")
    out(f"    建 collection + upsert {len(chunks)} 点 + payload 索引 severity：{time.time() - t0:.2f}s")

    t0 = time.time()
    qd_ranks: list[list[int]] = []
    for qv in qvecs:
        res = qc.query_points(collection_name=coll, query=qv.tolist(), limit=TOP_K).points
        qd_ranks.append([p.id for p in res])
    qd_ms = (time.time() - t0) * 1000 / len(queries)
    out(f"    30 条查询向量检索（top{TOP_K}）平均 {qd_ms:.1f} ms/条（本地模式纯 Python，非服务端性能）")
    res = qc.query_points(
        collection_name=coll,
        query=qvf.tolist(),
        limit=3,
        query_filter=models.Filter(must=[models.FieldCondition(key="severity", match=models.MatchValue(value="高危"))]),
    ).points
    out("    过滤查询：severity=高危 用 Filter(FieldCondition) → " + ", ".join(f"{p.payload['doc_id']}({p.score:.3f})" for p in res))
    # 两库结果一致性（同一向量、同一距离：余弦）
    same = sum(1 for a, b in zip(vec_ranks, qd_ranks) if a[:5] == b[:5])
    out(f"    pgvector 与 Qdrant top5 完全一致：{same}/{len(queries)} 条（同为余弦距离，排序应一致）")

    # ---------------- [4] BM25 ----------------
    out("\n[4] BM25（rank_bm25 BM25Okapi；jieba 分词，CVE 编号整体保留）")
    tokens = [tokenize(c.text) for c in chunks]
    bm25 = BM25Okapi(tokens)
    qtokens = [tokenize(q["question"]) for q in queries]
    bm25_ranks: list[list[int]] = []
    for qt in qtokens:
        scores = bm25.get_scores(qt)
        bm25_ranks.append([int(i) for i in np.argsort(-scores)[:TOP_K]])

    q_demo = "CVE-2024-10014 影响哪些 Redis 版本？"
    demo_i = [i for i, q in enumerate(queries) if q["question"] == q_demo][0]
    out(f"    分词示例：{q_demo!r} → {qtokens[demo_i]}")
    out(f"    BM25 top5：{[(chunks[i].doc_id, chunks[i].section[:12]) for i in bm25_ranks[demo_i][:5]]}")
    out(f"    向量 top5：{[(chunks[i].doc_id, chunks[i].section[:12]) for i in vec_ranks[demo_i][:5]]}")
    bm_scores_demo = bm25.get_scores(qtokens[demo_i])
    cos_demo = (qvecs[demo_i] @ C.T)
    out(f"    分数尺度对比：BM25 原始分范围 [{bm_scores_demo.min():.2f}, {bm_scores_demo.max():.2f}]（无上界），"
        f"余弦相似度范围 [{cos_demo.min():.3f}, {cos_demo.max():.3f}]（有界、集中）")
    out("    → 两种分数分布完全不同，直接相加会被 BM25 的大数值淹没 → 所以 RRF 用「排名」融合而不是「分数」")

    # ---------------- [5] 评测：纯向量 / 纯 BM25 / RRF 混合 ----------------
    out("\n[5] 30 条评测集对比（文档级判定，top3；拒答 4 条不参与召回统计）")
    methods = {
        "纯向量(pgvector)": vec_ranks,
        "纯向量(Qdrant)": qd_ranks,
        "纯 BM25": bm25_ranks,
        "混合 RRF(向量+BM25)": [rrf([v, b]) for v, b in zip(vec_ranks, bm25_ranks)],
    }

    def agg(rank_map: list[list[int]], subset: list[int]) -> tuple[float, float, float]:
        h1 = h3 = mrr = 0.0
        for i in subset:
            a, b, c = metrics(rank_map[i], chunks, queries[i]["rel"])
            h1 += a
            h3 += b
            mrr += c
        n = len(subset) or 1
        return h1 / n, h3 / n, mrr / n

    answerable = [i for i, q in enumerate(queries) if q["rel"]]
    out(f"  参与统计：{len(answerable)} 条（拒答 {len(queries) - len(answerable)} 条）")
    out(f"  {'方法':22s} {'命中@1':>8s} {'命中@3':>8s} {'MRR':>7s}")
    out("  " + "-" * 50)
    overall: dict[str, tuple[float, float, float]] = {}
    for name, rm in methods.items():
        overall[name] = agg(rm, answerable)
        h1, h3, mrr = overall[name]
        out(f"  {name:22s} {h1*100:7.1f}% {h3*100:7.1f}% {mrr:7.3f}")

    # 按类型分组（只列有意义的类型）
    types = ["精确查询", "语义查询", "型号查询", "多跳问题"]
    out("\n  按查询类型（命中@1 / 命中@3 / MRR）")
    out(f"  {'类型':10s} {'条数':>4s}  " + "  ".join(f"{n:>20s}" for n in methods))
    for t in types:
        sub = [i for i in answerable if queries[i]["type"] == t]
        cells = []
        for name, rm in methods.items():
            h1, h3, mrr = agg(rm, sub)
            cells.append(f"{h1*100:5.1f}/{h3*100:5.1f}/{mrr:.3f}")
        out(f"  {t:10s} {len(sub):4d}  " + "  ".join(f"{c:>20s}" for c in cells))

    # 纯向量失手、混合救回来的 case（证明为什么必须用混合检索）
    out("\n  混合 RRF 救回 / 带偏的 case（按 top1 是否命中对比 纯向量 vs 混合）：")
    hyb = methods["混合 RRF(向量+BM25)"]
    vec = vec_ranks
    saved, hurt = [], []
    for i in answerable:
        v1, _, _ = metrics(vec[i], chunks, queries[i]["rel"])
        h1, _, _ = metrics(hyb[i], chunks, queries[i]["rel"])
        if v1 == 0 and h1 == 1:
            saved.append(i)
        elif v1 == 1 and h1 == 0:
            hurt.append(i)
    for tag, lst in (("混合救回", saved), ("混合带偏", hurt)):
        out(f"  【{tag}】{len(lst)} 条")
        for i in lst:
            v1, _, _ = metrics(vec[i], chunks, queries[i]["rel"])
            h1, _, _ = metrics(hyb[i], chunks, queries[i]["rel"])
            bm1, _, _ = metrics(bm25_ranks[i], chunks, queries[i]["rel"])
            out(f"    · [{queries[i]['type']}] {queries[i]['question']} → 目标 {'/'.join(queries[i]['rel'])}")
            out(f"        纯向量 top1={chunks[vec[i][0]].doc_id}{'✔' if v1 else '✘'}"
                f" ｜ BM25 top1={chunks[bm25_ranks[i][0]].doc_id}{'✔' if bm1 else '✘'}"
                f" ｜ 混合 top1={chunks[hyb[i][0]].doc_id}{'✔' if h1 else '✘'}")

    out.close()


if __name__ == "__main__":
    main()
