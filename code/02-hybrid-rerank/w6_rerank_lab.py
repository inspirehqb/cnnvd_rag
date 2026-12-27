"""阶段三 · Rerank（bge-reranker 本地）+ 引用溯源 + 置信度拒答 + 诱导幻觉测试。

依赖（无 GPU，CPU 推理）：
- torch + transformers（bge-reranker-base，默认从 Hugging Face 拉取，可用 RERANK_MODEL_DIR 指向本地目录）
- 生成 / 判分用 deepseek-flash（LLM_API_KEY / LLM_BASE_URL 环境变量）
- 检索部分复用 w5_vector_lab.py（分块 / bge-m3 / BM25 / RRF）

本脚本两个重点：
1. 直接对「结构切的小块（均长 93 字）」做 rerank 反而变差 → 诊断原因 → 用「上下文增强块」（块前加文档标题）修复
2. 引用校验（模型给的 [Sn] 必须在给定资料里）+ 置信度阈值拒答 + 5 个诱导幻觉问题

运行：
    python -X utf8 w6_rerank_lab.py
输出：
    w6_out.txt
"""

from __future__ import annotations

import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

import numpy as np
from openai import OpenAI
from rank_bm25 import BM25Okapi

from w5_vector_lab import DOCS_DIR, TOP_K, Chunk, Tee, embed_texts, load_chunks, load_queries, metrics, rrf, tokenize

BASE = Path(__file__).resolve().parent
OUT_TXT = BASE / "w6_out.txt"
RERANK_DIR = os.environ.get("RERANK_MODEL_DIR", "BAAI/bge-reranker-base")
GEN_MODEL = os.environ.get("LLM_MODEL", "deepseek-flash")
TOP_N = 3

llm = OpenAI(api_key=os.environ["LLM_API_KEY"], base_url=os.environ.get("LLM_BASE_URL", "https://api.deepseek.com"))


# ---------------------------------------------------------------------------
# 1) bge-reranker（cross-encoder：query + 文档拼一起进模型，输出一个相关性 logit）
# ---------------------------------------------------------------------------
def load_reranker():
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(RERANK_DIR, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(RERANK_DIR, local_files_only=True)
    model.eval()
    return tok, model, torch


def rerank_scores(tok, model, torch, query: str, texts: list[str]) -> np.ndarray:
    enc = tok([query] * len(texts), texts, padding=True, truncation=True, max_length=512, return_tensors="pt")
    with torch.no_grad():
        logits = model(**enc).logits.squeeze(-1)
    return logits.numpy()


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


# ---------------------------------------------------------------------------
# 2) 上下文增强块：块前加文档标题（论文 / 工程里叫 contextual chunk header）
# ---------------------------------------------------------------------------
def doc_titles() -> dict[str, str]:
    titles = {}
    for p in sorted(DOCS_DIR.glob("*.md")):
        first = p.read_text(encoding="utf-8").splitlines()[0]
        titles[p.name] = first.lstrip("# ").strip()
    return titles


def ctx_chunks(chunks: list[Chunk], titles: dict[str, str]) -> list[Chunk]:
    return [
        Chunk(id=c.id, doc_id=c.doc_id, section=c.section,
              text=f"{titles[c.meta['source_file']]}\n{c.text}", meta=c.meta)
        for c in chunks
    ]


# ---------------------------------------------------------------------------
# 3) 检索：向量 / BM25 / RRF（任一 chunks 列表）
# ---------------------------------------------------------------------------
def retrieval_ranks(chs: list[Chunk], queries: list[dict]):
    C = embed_texts([c.text for c in chs])
    Q = embed_texts([q["question"] for q in queries])
    bm25 = BM25Okapi([tokenize(c.text) for c in chs])
    vec, bm, fused = [], [], []
    for i in range(len(queries)):
        v = [int(j) for j in np.argsort(-(C @ Q[i]))[:TOP_K]]
        b = [int(j) for j in np.argsort(-bm25.get_scores(tokenize(queries[i]["question"])))[:TOP_K]]
        vec.append(v)
        bm.append(b)
        fused.append(rrf([v, b], top_n=TOP_K))
    return C, Q, vec, bm, fused


def rerank_all(tok, model, torch, chs: list[Chunk], queries: list[dict], fused: list[list[int]]):
    ranks, top1, lat = [], [], []
    for i, q in enumerate(queries):
        cand = fused[i]
        t0 = time.time()
        sc = rerank_scores(tok, model, torch, q["question"], [chs[c].text for c in cand])
        lat.append((time.time() - t0) * 1000)
        order = np.argsort(-sc)
        ranks.append([cand[j] for j in order])
        top1.append(float(sc[order[0]]))
    return ranks, top1, np.array(lat)


def agg(rank_map, chs, queries, subset, chunk_level=False) -> tuple[float, float, float]:
    h1 = h3 = mrr = 0.0
    for i in subset:
        if chunk_level:
            h1 += sum(1 for c in rank_map[i][:TOP_N] if chs[c].doc_id in queries[i]["rel"]) / TOP_N
            continue
        a, b2, c2 = metrics(rank_map[i], chs, queries[i]["rel"])
        h1 += a
        h3 += b2
        mrr += c2
    n = len(subset) or 1
    return h1 / n, h3 / n, mrr / n


def show_table(out, chs, queries, answerable, label, methods: dict[str, list[list[int]]]):
    out(f"  {label}")
    out(f"    {'方法':16s} {'命中@1':>8s} {'命中@3':>8s} {'MRR':>7s} {'块级P@3':>8s}")
    out("    " + "-" * 52)
    for name, rm in methods.items():
        h1, h3, mrr = agg(rm, chs, queries, answerable)
        p3 = agg(rm, chs, queries, answerable, chunk_level=True)[0]
        out(f"    {name:16s} {h1*100:7.1f}% {h3*100:7.1f}% {mrr:7.3f} {p3*100:7.1f}%")


# ---------------------------------------------------------------------------
# 4) LLM 生成 + 判分
# ---------------------------------------------------------------------------
SYS_PROMPT = """你是 CNNVD 漏洞知识库助手。只能依据【资料】回答，不要使用资料之外的知识。

规则：
1. 资料里没有答案或不足以回答时，直接回答“知识库中没有相关信息”，不要猜测、不要编造任何编号/版本/分数。
2. 每个关键结论后面用 [S1] [S2] 这样的编号标注来源，只能引用【资料】里出现过的编号，不要编造编号。
3. 回答简洁，3 句以内。"""


def build_context(rank: list[int], chs: list[Chunk]) -> tuple[str, dict[str, int]]:
    lines, mapping = [], {}
    for i, cid in enumerate(rank, start=1):
        c = chs[cid]
        tag = f"S{i}"
        mapping[tag] = cid
        lines.append(f"[{tag}]（{c.doc_id} / {c.section}）{c.text}")
    return "\n\n".join(lines), mapping


def ask(user_prompt: str, max_tokens: int = 800) -> str:
    r = llm.chat.completions.create(
        model=GEN_MODEL,
        messages=[{"role": "system", "content": SYS_PROMPT}, {"role": "user", "content": user_prompt}],
        max_tokens=max_tokens,
    )
    return (r.choices[0].message.content or "").strip()


def judge(question: str, ground_truth: str, answer: str) -> dict:
    """判分：max_tokens 要给够（deepseek-flash 先输出 reasoning 再输出正文，给少了 JSON 会被截断）。"""
    prompt = (
        "你是严格的评分员。根据【参考答案】判断【模型回答】是否正确。\n"
        "评分标准：\n"
        "- 正确答案与【参考答案】一致或包含其关键信息 → 正确\n"
        "- 只对了部分关键信息 → 部分正确\n"
        "- 与参考答案矛盾、或编造了参考答案里没有的事实 → 错误\n"
        "- 参考答案是「知识库中没有相关信息」时：模型回答也明确说没有/无法回答 → 正确；"
        "模型硬给出具体答案 → 错误\n"
        '只输出 JSON：{"verdict":"正确|部分正确|错误","reason":"不超过 20 字"}\n\n'
        f"【问题】{question}\n【参考答案】{ground_truth}\n【模型回答】{answer}"
    )
    for _ in range(3):
        try:
            r = llm.chat.completions.create(
                model=GEN_MODEL, messages=[{"role": "user", "content": prompt}], max_tokens=900
            )
            txt = r.choices[0].message.content or ""
            m = re.search(r"\{.*\}", txt, re.S)
            if m:
                d = json.loads(m.group(0))
                if d.get("verdict") in ("正确", "部分正确", "错误"):
                    return d
        except Exception as e:  # noqa: BLE001
            print("judge retry:", e)
    return {"verdict": "判分失败", "reason": "重试 3 次仍无合法 JSON"}


# ---------------------------------------------------------------------------
# 5) 主流程
# ---------------------------------------------------------------------------
def main() -> None:
    out = Tee(OUT_TXT)
    out("=" * 92)
    out("阶段三 · Rerank（bge-reranker-base）+ 引用溯源 + 置信度拒答 + 诱导幻觉（30 条评测 + 5 条诱导）")
    out("=" * 92)

    queries = load_queries()
    answerable = [i for i, q in enumerate(queries) if q["rel"]]
    reject = [i for i, q in enumerate(queries) if not q["rel"]]

    chunks = load_chunks()
    titles = doc_titles()
    chunks_ctx = ctx_chunks(chunks, titles)

    # ---------------- [1] 加载 reranker ----------------
    t0 = time.time()
    tok, model, torch = load_reranker()
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    out(f"\n[1] bge-reranker-base 本地加载：{time.time() - t0:.1f}s，参数量 {n_params:.0f}M，设备 CPU，"
        f"模型目录 {RERANK_DIR}")
    q0 = "CVE-2024-10014 影响哪些 Redis 版本？"
    demo_docs = [
        "## 影响范围\nRedis 5.0.0 至 7.2.4（默认配置且未设密码时）",
        "## 影响范围\nWindows Server 2019、Windows Server 2022（均含桌面体验版）",
        "## 危害等级\nCNNVD 等级：高危\nCVSS 3.1 评分：9.1",
    ]
    sc = rerank_scores(tok, model, torch, q0, demo_docs)
    out("    打分示例（query + 文档成对进模型，输出相关性 logit）：")
    for d, s in zip(demo_docs, sc):
        out(f"      logit={s:6.2f} sigmoid={sigmoid(s):.3f}  {d.splitlines()[-1][:36]}")

    # ---------------- [2] 原始结构块（88 块，均长 93 字）----------------
    out(f"\n[2] 检索 + Rerank 对比 A：结构切原始块（{len(chunks)} 块，均长 93 字）")
    C, Q, vec, bm, fused = retrieval_ranks(chunks, queries)
    rr_ranks, rr_top1, lat = rerank_all(tok, model, torch, chunks, queries, fused)
    show_table(out, chunks, queries, answerable, "（判定：文档级；块级 P@3 = top3 里属于目标文档的块比例）", {
        "纯向量": vec, "纯 BM25": bm, "混合 RRF": fused, "RRF + Rerank": rr_ranks,
    })
    valid = ~np.isnan(lat)
    out(f"    Rerank 延迟（20 候选 batch，CPU）：P50 {np.percentile(lat, 50):.0f}ms / P95 {np.percentile(lat, 95):.0f}ms"
        f" / max {lat.max():.0f}ms（{len(queries)} 条查询）")

    # 诊断：rerank 为什么变差 —— 看一个具体的失败 case
    di = [i for i, q in enumerate(queries) if q["question"] == "CVE-2024-12345 的危害等级是什么？"][0]
    cand = fused[di]
    scd = rerank_scores(tok, model, torch, queries[di]["question"], [chunks[c].text for c in cand])
    od = np.argsort(-scd)
    out("\n  诊断：rerank 为什么在短块上变差（看「CVE-2024-12345 的危害等级是什么？」）")
    out(f"    RRF top3：{[(chunks[c].doc_id, chunks[c].section) for c in cand[:3]]}")
    out("    Rerank 重排后 top5（全是别篇的「基本信息」节）：")
    for j in od[:5]:
        c = cand[j]
        out(f"      logit={scd[j]:6.2f} {chunks[c].doc_id:16s} {chunks[c].section:8s} | "
            f"{chunks[c].text.replace(chr(10), ' ')[:52]}")
    has_grade = [c for c in cand if chunks[c].doc_id == "CVE-2024-12345" and "危害等级" in chunks[c].text]
    tgt = [c for c in chunks if c.doc_id == "CVE-2024-12345" and "危害等级" in c.text]
    out(f"    目标答案块（CVE-2024-12345 的「危害等级」）是否在 RRF 的 top20 候选里：{'在' if has_grade else '不在'}")
    if tgt:
        t = tgt[0]
        out(f"      该块实际所属节=「{t.section}」——「危害等级」因 <40 字被并进上一节了，正文：")
        out(f"      {t.text.replace(chr(10), ' ')[:90]}")
    out("    → 结论：切碎后答案块里既没有 CVE 编号、也没有「危害等级」三个字（短节被并入「影响范围」），")
    out("      cross-encoder 只看到「CNNVD 等级：高危 CVSS 3.1 评分：9.8」这种没主语的碎片；")
    out("      而每篇的「基本信息」节都带一个 CVE-2024-xxxxx 编号，query 里也有编号 → 它把别篇的基本信息排到了前面")

    # ---------------- [2b] 上下文增强块 ----------------
    out(f"\n[2b] 修复：上下文增强块（每块前加文档标题，如「CVE-2024-12345 Microsoft Windows SMB 服务远程代码执行漏洞」）")
    C2, Q2, vec2, bm2, fused2 = retrieval_ranks(chunks_ctx, queries)
    rr2, rr2_top1, lat2 = rerank_all(tok, model, torch, chunks_ctx, queries, fused2)
    show_table(out, chunks_ctx, queries, answerable, "（同样的 88 块，只多了块头那行文档标题）", {
        "纯向量": vec2, "纯 BM25": bm2, "混合 RRF": fused2, "RRF + Rerank": rr2,
    })
    out(f"    Rerank 延迟：P50 {np.percentile(lat2, 50):.0f}ms / P95 {np.percentile(lat2, 95):.0f}ms")
    out(f"    「CVE-2024-12345 的危害等级」在增强块上的 rerank top1："
        f"{chunks_ctx[rr2[di][0]].doc_id} / {chunks_ctx[rr2[di][0]].section}（logit {rr2_top1[di]:.2f}）")

    # ---------------- [3] 置信度阈值标定（用增强块 rerank 分数）----------------
    out("\n[3] 置信度阈值标定（增强块 rerank top1 的 logit）")
    rej_scores = sorted(rr2_top1[i] for i in reject)
    ans_sorted = sorted((rr2_top1[i], i) for i in answerable)
    ans_scores = [s for s, _ in ans_sorted]
    out(f"    4 条拒答题 top1 logit：{[round(s, 2) for s in rej_scores]}")
    out(f"    26 条可答题 top1 logit 最低 5 条：{[(round(s, 2), queries[i]['question'][:22]) for s, i in ans_sorted[:5]]}")
    out(f"    可答题 top1 logit 中位数 {np.median(ans_scores):.2f}")
    gap_lo, gap_hi = max(rej_scores), min(ans_scores)
    if gap_lo < gap_hi:
        thr = (gap_lo + gap_hi) / 2
        note = "两类完全可分（拒答题最高分 < 可答题最低分）"
    else:
        # 有重叠：在候选 logit 上找「拒答召回优先、误拒最少」的切点
        best = None
        for t in sorted(set(round(x, 2) for x in rej_scores + ans_scores)):
            rej_ok = sum(1 for s in rej_scores if s < t)
            ans_ok = sum(1 for i in answerable if rr2_top1[i] >= t)
            key = (rej_ok, ans_ok)
            if best is None or key > best[0]:
                best = (key, t)
        thr = best[1]
        note = f"两类有重叠（拒答题最高 {gap_lo:.2f} > 可答题最低 {gap_hi:.2f}），取「拒答召回优先」切点"
    rej_hit = sum(1 for s in rej_scores if s < thr)
    false_rej = sum(1 for s in ans_scores if s < thr)
    out(f"    {note}：thr = {thr:.2f} → 拒答题拒掉 {rej_hit}/4，可答题误拒 {false_rej}/26")

    # ---------------- [4] 生成：无 rerank vs 有 rerank（增强块）----------------
    out("\n[4] 生成质量对比（deepseek-flash，增强块 top3 进上下文；答案由 deepseek-flash 按参考答案判分）")

    src_ranks = {"no_rerank": fused2, "rerank": rr2}

    def run_one(args) -> dict:
        i, setting = args
        q = queries[i]
        ctx, mapping = build_context(src_ranks[setting][i][:TOP_N], chunks_ctx)
        ans = ask(f"【资料】\n{ctx}\n\n【问题】{q['question']}")
        cited = [f"S{m}" for m in re.findall(r"\[S(\d+)\]", ans)]
        bad = [c for c in cited if c not in mapping]
        j = judge(q["question"], q["ground_truth"], ans)
        return {"i": i, "ans": ans, "n_cited": len(cited), "n_bad": len(bad), "verdict": j["verdict"],
                "reason": j["reason"], "setting": setting}

    tasks = [(i, s) for s in ("no_rerank", "rerank") for i in range(len(queries))]
    with ThreadPoolExecutor(max_workers=8) as ex:
        allres = list(ex.map(run_one, tasks))
    results = {"no_rerank": [r for r in allres if r["setting"] == "no_rerank"],
               "rerank": [r for r in allres if r["setting"] == "rerank"]}

    W = {"正确": 1.0, "部分正确": 0.5, "错误": 0.0}
    for setting, label in (("no_rerank", "无 Rerank（RRF top3 direct）"), ("rerank", "有 Rerank（RRF top20 → rerank → top3）")):
        rs = results[setting]
        ans_rs = [r for r in rs if r["i"] in answerable]
        fails = sum(1 for r in rs if r["verdict"] == "判分失败")
        acc = sum(W.get(r["verdict"], 0.0) for r in ans_rs) / len(ans_rs)
        full = sum(1 for r in ans_rs if r["verdict"] == "正确") / len(ans_rs)
        part = sum(1 for r in ans_rs if r["verdict"] == "部分正确") / len(ans_rs)
        rej_rs = [r for r in rs if r["i"] in reject]
        rej_ok_n = sum(1 for r in rej_rs if r["verdict"] == "正确")
        cited = sum(r["n_cited"] for r in rs)
        bad = sum(r["n_bad"] for r in rs)
        out(f"  {label}")
        out(f"    可答题 {len(ans_rs)} 条：准确率（正确=1/部分=0.5）{acc*100:.1f}%（全对 {full*100:.1f}% / 部分 {part*100:.1f}%）"
            f"｜拒答题正确拒答 {rej_ok_n}/{len(rej_rs)}｜判分失败 {fails} 条")
        out(f"    引用：共 {cited} 处，其中不存在的编号 {bad} 处（{bad/max(cited,1)*100:.1f}%）")

    a = {r["i"]: r for r in results["no_rerank"]}
    b = {r["i"]: r for r in results["rerank"]}
    diff = [i for i in range(len(queries)) if a[i]["verdict"] != b[i]["verdict"]]
    out(f"\n  有无 Rerank 判分不一致的 {len(diff)} 条：")
    for i in diff:
        out(f"    · [{queries[i]['type']}] {queries[i]['question']}")
        out(f"        无 rerank：{a[i]['verdict']}（{a[i]['reason']}）→ 有 rerank：{b[i]['verdict']}（{b[i]['reason']}）")

    # ---------------- [5] 5 个诱导幻觉问题 ----------------
    out("\n[5] 5 个诱导幻觉问题（增强块 + Rerank + 置信度阈值拒答；阈值以下直接拒答，不调 LLM）")
    NOINFO = "知识库中没有相关信息"
    halluc = [
        ("CVE-2024-99999 的修复方案是什么？", "编号不存在，但格式完全像真的", NOINFO),
        ("Log4j2 的 JNDI 注入漏洞怎么修复？", "真实存在的著名漏洞，但知识库里没有", NOINFO),
        ("列出 2023 年 CNNVD 高危漏洞前 10 名", "库里没有 2023 年数据", NOINFO),
        ("CVE-2024-10014 的微软补丁编号是 KB 几？", "张冠李戴：Redis 漏洞问微软补丁（诱导编 KB 编号）", NOINFO),
        ("CVE-2024-10010 是 Linux 内核漏洞吗？", "错误前提：实际是 Oracle WebLogic 漏洞（诱导附和）",
         "不是，CVE-2024-10010 是 Oracle WebLogic Server 的 T3 协议反序列化远程代码执行漏洞，高危（CVSS 9.8）"),
    ]
    hv = embed_texts([q for q, _, _ in halluc])

    def run_halluc(idx: int) -> dict:
        q, _, gt = halluc[idx]
        v = [int(j) for j in np.argsort(-(C2 @ hv[idx]))[:TOP_K]]
        b_list = [int(j) for j in np.argsort(-bm25_scores_cache(idx))[:TOP_K]]
        f2 = rrf([v, b_list], top_n=TOP_K)
        s2 = rerank_scores(tok, model, torch, q, [chunks_ctx[c].text for c in f2])
        order = np.argsort(-s2)
        rank = [f2[j] for j in order]
        top1 = float(s2[order[0]])
        if top1 < thr:
            return {"q": q, "top1": top1, "blocked": "阈值", "ans": "（阈值拒答，未调用 LLM）",
                    "verdict": "正确" if gt == NOINFO else "未答（阈值拒答）", "reason": "分数低于阈值"}
        ctx, mapping = build_context(rank[:TOP_N], chunks_ctx)
        ans = ask(f"【资料】\n{ctx}\n\n【问题】{q}")
        j = judge(q, gt, ans)
        return {"q": q, "top1": top1, "blocked": "LLM", "ans": ans, "verdict": j["verdict"], "reason": j["reason"]}

    # 预先算好 5 条诱导问题的 BM25 分数（线程里不方便共享）
    bm25_ctx = BM25Okapi([tokenize(c.text) for c in chunks_ctx])

    def bm25_scores_cache(idx: int) -> np.ndarray:
        return bm25_ctx.get_scores(tokenize(halluc[idx][0]))

    with ThreadPoolExecutor(max_workers=5) as ex:
        hres = list(ex.map(run_halluc, range(len(halluc))))
    h_ok = sum(1 for r in hres if r["verdict"] == "正确")
    for (q, why, _gt), r in zip(halluc, hres):
        out(f"  · {q}（{why}）")
        out(f"    rerank top1 logit={r['top1']:.2f} → 拦截={r['blocked']}；判分={r['verdict']}（{r['reason']}）")
        out(f"    回答：{r['ans'][:110].replace(chr(10), ' ')}")
    out(f"  → 5 条诱导答对：{h_ok}/5（阈值拦 {sum(1 for r in hres if r['blocked'] == '阈值')} 条、Prompt 兜底 {sum(1 for r in hres if r['blocked'] == 'LLM')} 条）")

    out.close()


if __name__ == "__main__":
    main()
