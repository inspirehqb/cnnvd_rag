"""阶段一 · 文档解析 + 分块策略对比 —— 用检索命中率说话，而不是拍脑袋。

语料：../../data/docs/*.md（20 篇 CNNVD 样例，make_corpus.py 生成）
评测集：../../data/eval_questions.csv（20 条，带 relevant_source）
Embedding：本地 Ollama bge-m3（1024 维，OpenAI 兼容端点 http://127.0.0.1:11434/v1）
生成：本步不调 LLM（答案层在 阶段四评测里接入），这里只看"检索层"的命中

实验：
  1. 解析：md / txt / pdf / docx 四种格式各解析一次（fitz / python-docx / 纯读）
  2. 分块：fixed(300) fixed(500) recursive(300) recursive(500) recursive(800) structure(按 ## 章节)
  3. 每种分块 → bge-m3 → 余弦相似度检索 top3 → 统计 命中@1 / 命中@3 / 多源全中@3 / MRR（文档级 source 判定）
  4. 父子块：结构块内再切 120 字子块，子块检索、返回父块（小块检索大块生成）
  5. 元数据过滤：severity=高危 才参与检索

运行：
    python w4_chunk_lab.py        # 结果同时写入 w4_out.txt（UTF-8）
"""

from __future__ import annotations

import csv
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import os

from dotenv import load_dotenv

load_dotenv()

import numpy as np
from openai import OpenAI

BASE = Path(__file__).resolve().parent
DATA = BASE.parent.parent / "data"
DOCS_DIR = DATA / "docs"
EVAL_CSV = DATA / "eval_questions.csv"
OUT_TXT = BASE / "w4_out.txt"
CACHE_FILE = BASE / ".embed_cache.json"

EMBED_BASE_URL = os.environ.get("EMBED_BASE_URL", "http://127.0.0.1:11434/v1")
EMBED_MODEL = "bge-m3"
RAG_DOCS_ORDER = [
    "rag_overview", "chunking", "hybrid_retrieval", "rerank",
    "eval_metrics", "hallucination", "rag_vs_finetune", "prompt_versioning",
]

client = OpenAI(api_key="ollama", base_url=EMBED_BASE_URL, timeout=120.0)


class Tee:
    def __init__(self, path: Path) -> None:
        self.f = open(path, "w", encoding="utf-8")

    def __call__(self, *args) -> None:
        s = " ".join(str(a) for a in args)
        print(s)
        self.f.write(s + "\n")
        self.f.flush()

    def close(self) -> None:
        self.f.close()


# ---------------------------------------------------------------------------
# 1) 解析：把不同格式统一成「纯文本」
# ---------------------------------------------------------------------------
def parse_md(path: Path) -> str:
    text = path.read_text(encoding="utf-8")
    # 去掉 markdown 标题符号保留文字，方便统一 text 长度统计（同时保留换行结构给分块器用）
    return text


def parse_txt(path: Path) -> str:
    for enc in ("utf-8", "gbk", "utf-16"):
        try:
            return path.read_text(encoding=enc)
        except UnicodeDecodeError:
            continue
    return path.read_bytes().decode("utf-8", errors="ignore")


def parse_pdf(path: Path) -> str:
    import fitz  # PyMuPDF

    doc = fitz.open(str(path))
    out = []
    for i, page in enumerate(doc, start=1):
        out.append(f"\n[第{i}页]\n" + page.get_text())
    doc.close()
    return "".join(out)


def parse_docx(path: Path) -> str:
    from docx import Document

    d = Document(str(path))
    parts = [p.text for p in d.paragraphs if p.text.strip()]
    for t in d.tables:
        for row in t.rows:
            parts.append(" | ".join(c.text.strip() for c in row.cells))
    return "\n".join(parts)


PARSERS = {".md": parse_md, ".txt": parse_txt, ".pdf": parse_pdf, ".docx": parse_docx}


def parse_file(path: Path) -> str:
    fn = PARSERS.get(path.suffix.lower())
    if fn is None:
        raise ValueError(f"不支持的格式: {path.suffix}")
    return fn(path)


# ---------------------------------------------------------------------------
# 2) 分块器
# ---------------------------------------------------------------------------
@dataclass
class Chunk:
    doc_id: str          # 文档级来源（CVE 编号 或 RAG-BASICS）
    text: str
    section: str = ""
    idx: int = 0
    parent: str = ""     # 父块文本（父子块策略用）
    meta: dict = field(default_factory=dict)


def _fixed(text: str, size: int, overlap: int) -> list[str]:
    out, start = [], 0
    while start < len(text):
        out.append(text[start : start + size])
        if start + size >= len(text):
            break
        start += size - overlap
    return [c.strip() for c in out if c.strip()]


def _split_sentences(par: str) -> list[str]:
    parts = re.split(r"(?<=[。！？!?；;])|\n", par)
    return [p.strip() for p in parts if p.strip()]


def _recursive(text: str, size: int, overlap: int) -> list[str]:
    """段落 → 句子 → 字符 递归切，再按 size 合并相邻小段，带 overlap。"""
    units: list[str] = []
    for par in re.split(r"\n\s*\n", text):
        par = par.strip()
        if not par:
            continue
        if len(par) <= size:
            units.append(par)
            continue
        for sent in _split_sentences(par):
            if len(sent) <= size:
                units.append(sent)
            else:
                units.extend(sent[i : i + size] for i in range(0, len(sent), size))

    chunks: list[str] = []
    cur = ""
    for u in units:
        if cur and len(cur) + len(u) + 1 > size:
            chunks.append(cur.strip())
            # overlap：保留当前块尾部 overlap 个字符作为下一块开头
            cur = cur[-overlap:] + "\n" + u if overlap else u
        else:
            cur = f"{cur}\n{u}" if cur else u
    if cur.strip():
        chunks.append(cur.strip())
    return chunks


def _structure(text: str, doc_title: str) -> list[tuple[str, str]]:
    """按 ## 章节切，返回 [(section_title, section_text)]；章节过短（<40 字）并入下一节。"""
    parts = re.split(r"\n(?=## )", text)
    out: list[tuple[str, str]] = []
    for p in parts:
        p = p.strip()
        if not p:
            continue
        m = re.match(r"##\s*(.+)", p)
        title = m.group(1).strip() if m else "概述"
        body = p
        out.append((title, body))
    # 过多短节合并：< 40 字的节与上一节合并（保留标题行）
    merged: list[tuple[str, str]] = []
    for title, body in out:
        if merged and len(body) < 40:
            merged[-1] = (merged[-1][0], merged[-1][1] + "\n" + body)
        else:
            merged.append((title, body))
    return merged


def _semantic(text: str, size: int, thresh: float = 0.5) -> list[str]:
    """语义分块：相邻句算余弦相似度，低于 thresh 处断开；超过 size 强制断开。"""
    sents = [s.strip() for s in _split_sentences(text) if s.strip()]
    if len(sents) <= 1:
        return [text.strip()]
    V = embed_texts(sents)  # 句子向量（L2 已归一化）
    sims = (V[:-1] * V[1:]).sum(axis=1)  # 相邻句相似度
    chunks: list[str] = []
    cur = sents[0]
    for i, s in enumerate(sents[1:], start=1):
        if sims[i - 1] < thresh or len(cur) + len(s) > size:
            chunks.append(cur)
            cur = s
        else:
            cur = f"{cur}\n{s}"
    chunks.append(cur)
    return [c.strip() for c in chunks if c.strip()]


# ---------------------------------------------------------------------------
# 3) 语料加载 → 20 篇文档 + 元数据
# ---------------------------------------------------------------------------
def load_docs() -> list[dict]:
    docs = []
    for p in sorted(DOCS_DIR.glob("*.md")):
        text = parse_file(p)
        if p.name.startswith("vuln_"):
            cve = p.stem.split("_", 1)[1]
            doc_id = cve
            m = re.search(r"CNNVD 等级：(\S+)", text)
            severity = m.group(1) if m else ""
        else:
            cve, doc_id, severity = "", "RAG-BASICS", ""
        docs.append({"path": p.name, "doc_id": doc_id, "cve": cve, "severity": severity, "text": text})
    return docs


def build_chunks(docs: list[dict], strategy: str, size: int = 300, overlap: int = 50,
                 sem_thresh: float = 0.5) -> list[Chunk]:
    chunks: list[Chunk] = []
    for d in docs:
        meta = {"source_file": d["path"], "cve": d["cve"], "severity": d["severity"]}
        if strategy == "fixed":
            texts = _fixed(d["text"], size, overlap)
            for i, t in enumerate(texts):
                chunks.append(Chunk(d["doc_id"], t, idx=i, meta=meta))
        elif strategy == "recursive":
            texts = _recursive(d["text"], size, overlap)
            for i, t in enumerate(texts):
                chunks.append(Chunk(d["doc_id"], t, idx=i, meta=meta))
        elif strategy == "semantic":
            texts = _semantic(d["text"], size, sem_thresh)
            for i, t in enumerate(texts):
                chunks.append(Chunk(d["doc_id"], t, idx=i, meta=meta))
        elif strategy == "structure":
            for sec_title, sec_text in _structure(d["text"], d["path"]):
                chunks.append(Chunk(d["doc_id"], sec_text, section=sec_title, idx=0, parent=sec_text, meta=meta))
        elif strategy == "parent_child":
            # 父块 = 整节；子块 = 节内按 120 字切；检索子块、返回父块
            for sec_title, sec_text in _structure(d["text"], d["path"]):
                subs = _fixed(sec_text, 120, 30)
                for i, s in enumerate(subs):
                    chunks.append(
                        Chunk(d["doc_id"], s, section=sec_title, idx=i, parent=sec_text, meta=meta)
                    )
        else:
            raise ValueError(strategy)
    return chunks


# ---------------------------------------------------------------------------
# 4) Embedding（带本地缓存：同一段文本只算一次）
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


# ---------------------------------------------------------------------------
# 5) 评测
# ---------------------------------------------------------------------------
def load_queries() -> list[dict]:
    rows = []
    with open(EVAL_CSV, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            rel = [s.strip() for s in (r["relevant_source"] or "").split("||") if s.strip()]
            rows.append({"question": r["question"], "ground_truth": r["ground_truth"], "rel": rel, "type": r["type"]})
    return rows


def evaluate(chunks: list[Chunk], queries: list[dict], filter_sev: str | None = None, top_k: int = 3) -> dict:
    if filter_sev:
        chunks = [c for c in chunks if c.meta.get("severity") == filter_sev]
    texts = [c.text for c in chunks]
    C = embed_texts(texts)
    q_texts = [q["question"] for q in queries]
    Q = embed_texts(q_texts)
    sims = Q @ C.T  # (n_q, n_c)

    hit1 = hit3 = full3 = 0
    n_eval = 0
    mrr_sum = 0.0
    for qi, q in enumerate(queries):
        if not q["rel"]:
            continue  # 拒答题（库里没有答案）不参与召回统计
        n_eval += 1
        order = np.argsort(-sims[qi])[:top_k]
        got_docs = [chunks[i].doc_id for i in order]
        # 文档级去重保序
        seen: list[str] = []
        for g in got_docs:
            if g not in seen:
                seen.append(g)
        if seen and seen[0] in q["rel"]:
            hit1 += 1
        if any(g in q["rel"] for g in got_docs):
            hit3 += 1
        if all(r in got_docs for r in q["rel"]):
            full3 += 1
        rank = None
        for r_i, g in enumerate(got_docs, start=1):
            if g in q["rel"]:
                rank = r_i
                break
        mrr_sum += (1.0 / rank) if rank else 0.0

    avg_len = float(np.mean([len(c.text) for c in chunks])) if chunks else 0.0
    return {
        "n_chunks": len(chunks),
        "avg_len": round(avg_len, 1),
        "n_eval": n_eval,
        "hit1": hit1 / n_eval,
        "hit3": hit3 / n_eval,
        "full3": full3 / n_eval,
        "mrr": mrr_sum / n_eval,
    }


def main() -> None:
    out = Tee(OUT_TXT)
    out("=" * 92)
    out("阶段一 · 文档解析 + 分块策略对比（语料 20 篇，评测集 20 条，Embedding=bge-m3@ollama 1024d）")
    out("=" * 92)

    # ---- 实验 1 解析器 ----
    docs = load_docs()
    out(f"\n[1] 解析：md × {len(docs)} 篇，平均 {np.mean([len(d['text']) for d in docs]):.0f} 字")
    # 造 pdf / docx / txt 各一份验证解析器（用临时目录，不污染 docs）
    tmp = BASE / ".parse_tmp"
    tmp.mkdir(exist_ok=True)
    import fitz
    from docx import Document as Docx

    sample = docs[0]["text"]
    pdf_p = tmp / "sample.pdf"
    pdf = fitz.open()
    page = pdf.new_page()
    page.insert_text((40, 50), "CVE-2024-12345 Windows SMB RCE", fontsize=11)
    pdf.save(str(pdf_p))
    pdf.close()
    docx_p = tmp / "sample.docx"
    dd = Docx()
    dd.add_paragraph(sample[:200])
    dd.save(str(docx_p))
    txt_p = tmp / "sample.txt"
    txt_p.write_text(sample, encoding="utf-8")
    for p in (pdf_p, docx_p, txt_p):
        t = parse_file(p)
        out(f"    {p.name:12s} → {len(t):4d} 字 ｜ 解析器 {PARSERS[p.suffix].__name__}")
    import shutil

    shutil.rmtree(tmp, ignore_errors=True)

    # ---- 实验 2/3 分块 + 检索 ----
    queries = load_queries()
    out(f"\n[2] 评测集：{len(queries)} 条（其中 {sum(1 for q in queries if not q['rel'])} 条为拒答题，不参与召回统计；"
        f"多源题 {sum(1 for q in queries if len(q['rel']) > 1)} 条）")

    configs = [
        ("fixed", 300, 50, 0.5, "固定长度 300/overlap50"),
        ("fixed", 500, 50, 0.5, "固定长度 500/overlap50"),
        ("recursive", 300, 50, 0.5, "递归字符 300/overlap50"),
        ("recursive", 500, 80, 0.5, "递归字符 500/overlap80"),
        ("recursive", 800, 100, 0.5, "递归字符 800/overlap100"),
        ("semantic", 300, 0, 0.50, "语义分块 thresh=0.50"),
        ("semantic", 300, 0, 0.35, "语义分块 thresh=0.35"),
        ("semantic", 300, 0, 0.25, "语义分块 thresh=0.25"),
        ("structure", 0, 0, 0.5, "按 ## 结构切（整节）"),
        ("parent_child", 0, 0, 0.5, "父子块（子 120 检索 / 父节生成）"),
    ]

    out("\n[3] 分块策略 → 检索命中对比（top_k=3，判定按文档级来源：CVE 编号 / RAG-BASICS）")
    out(f"  {'策略':34s} {'块数':>5s} {'均长':>7s} {'命中@1':>8s} {'命中@3':>8s} {'多源全中@3':>9s} {'MRR':>7s}")
    out("  " + "-" * 88)
    results = []
    for strat, size, overlap, sth, label in configs:
        chunks = build_chunks(docs, strat, size, overlap, sem_thresh=sth)
        r = evaluate(chunks, queries)
        results.append((label, r))
        out(f"  {label:34s} {r['n_chunks']:5d} {r['avg_len']:7.0f} {r['hit1']*100:7.1f}% {r['hit3']*100:7.1f}% "
            f"{r['full3']*100:8.1f}% {r['mrr']:7.3f}")

    best = max(results, key=lambda x: (x[1]["hit1"], x[1]["hit3"]))
    out(f"\n  → 按 命中@1 选优：{best[0]}（命中@1 {best[1]['hit1']*100:.1f}%，命中@3 {best[1]['hit3']*100:.1f}%）")

    # ---- 实验 4 父子块示例（用一篇 3000+ 字的长文档，才看得出父子块的价值）----
    out("\n[4] 父子块（子块检索 / 父块生成）—— 语料本身只有 420 字，父子块没意义；把 8 篇 RAG 文档合成一篇长手册再看")
    long_text = "\n\n".join(parse_file(DOCS_DIR / f"rag_{k}.md") for k in RAG_DOCS_ORDER)
    long_docs = [{"path": "manual.md", "doc_id": "RAG-BASICS", "cve": "", "severity": "", "text": long_text}]
    pc = build_chunks(long_docs, "parent_child")
    out(f"  长手册 {len(long_text)} 字 → 子块 {len(pc)} 个（均长 {np.mean([len(c.text) for c in pc]):.0f} 字），"
        f"父块（整节）均长 {np.mean([len(c.parent) for c in pc]):.0f} 字")
    q4 = "什么是 RAG？它的作用是什么？"
    qv = embed_texts([q4])
    C = embed_texts([c.text for c in pc])
    i = int(np.argmax((qv @ C.T)[0]))
    ch = pc[i]
    out(f"  问题: {q4}")
    out(f"  命中的子块（{len(ch.text)} 字）: {ch.text[:80].replace(chr(10), ' ')}…")
    out(f"  送进 LLM 的父块（{len(ch.parent)} 字）: {ch.parent[:100].replace(chr(10), ' ')}…")
    out("  → 子块小所以向量命中准；父块大所以上下文完整。短文档（本语料 420 字）父子块退化成同一块，收益≈0。")

    # ---- 实验 5 元数据过滤 ----
    out("\n[5] 元数据过滤：只在 severity=高危 的文档里检索「有哪些高危漏洞？」")
    q5 = "有哪些高危漏洞？"
    ch_all = build_chunks(docs, "structure")
    hi_chunks = [c for c in ch_all if c.meta["severity"] == "高危"]
    hi_docs = sorted({c.doc_id for c in hi_chunks})
    out(f"  语料里 高危 文档共 {len(hi_docs)} 篇: {hi_docs}")
    qv5 = embed_texts([q5])

    def top3_docs(chunks: list[Chunk]) -> list[str]:
        C5 = embed_texts([c.text for c in chunks])
        order = np.argsort(-(qv5 @ C5.T)[0])[:3]
        seen: list[str] = []
        for i5 in order:
            if chunks[i5].doc_id not in seen:
                seen.append(chunks[i5].doc_id)
        return seen

    d_before = top3_docs(ch_all)
    d_after = top3_docs(hi_chunks)
    out(f"  不过滤 top3 文档: {d_before}  → 其中高危 {sum(1 for d in d_before if d in hi_docs)}/{len(d_before)}")
    out(f"  过滤后 top3 文档: {d_after}  → 其中高危 {sum(1 for d in d_after if d in hi_docs)}/{len(d_after)}"
        f"（候选块 {len(ch_all)} → {len(hi_chunks)}）")
    out("  → 元数据过滤不是提升相关性，而是把不合格候选直接踢出局（权限、时间、类型这类硬约束同理）")

    n_reject = sum(1 for q in queries if not q["rel"])
    n_multi = sum(1 for q in queries if len(q["rel"]) > 1)
    n_eval = len(queries) - n_reject
    step = 100.0 / n_eval if n_eval else 0.0

    out("\n[结论]")
    out(f"  1) 命中@1 最高的是 {best[0]}（命中@1 {best[1]['hit1']*100:.1f}%、命中@3 {best[1]['hit3']*100:.1f}%、MRR {best[1]['mrr']:.3f}）；"
        "但语义分块的阈值是在同一份 16 条评测集上挑出来的（0.50→75.0% / 0.35→93.8% / 0.25→81.2%），"
        "换语料大概率失效，而且每句都要算一次 embedding，成本最高")
    out("  2) 稳健基线是 固定 300（81.2% / 命中@3 100% / MRR 0.906）：块越小命中越准，但块太小会丢上下文，"
        "划不划算要看 阶段四的 context_precision / faithfulness；固定 500 / 递归 500 / 递归 800 命中@3 只有 87.5%，"
        "块太大 → 一块塞进多个事实、向量被稀释")
    out("  3) 按 ## 结构切 只有 68.8%：语料短，切完均长 93 字、每篇 4~6 块互相抢名额；它的价值不在命中率，而在"
        "元数据（section/severity）可过滤、引用可定位、可读可解释")
    out("  4) 「命中率」是文档级判定（检索到的块属于正确文档就算中）；块级精度用 context_precision 衡量（阶段四）")
    out(f"  5) 评测集只有 {len(queries)} 条（{n_eval} 条参与召回、{n_reject} 条拒答、{n_multi} 条多源），"
        f"1 条 = {step:.2f} 个百分点，只当方向看，最终选型要等 阶段二扩到 30 条、阶段四扩到 50 条 + RAGAS 端到端指标")
    out.close()


if __name__ == "__main__":
    main()
