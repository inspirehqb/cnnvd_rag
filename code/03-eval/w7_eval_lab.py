"""阶段四 · RAGAS 评测 + Bad Case 闭环（基线 v0 vs 优化后 v1，50 条评测集）。

两套配置（同一份语料 20 篇 / 88 块）：
  基线 v0（最小可用 RAG）：原始结构块 + 纯向量 top3 + 朴素 Prompt
                          （无 BM25 / 无 rerank / 无元数据过滤 / 无阈值拒答 / 无引用约束）
  优化 v1（阶段二~四全链路）：上下文增强块（块头文档标题）
                          + CVE 编号元数据过滤（query 含语料内 CVE 编号 → 候选锁定到该文档）
                          + RRF 混合检索（向量 top20 + BM25 top20）
                          + bge-reranker-base 重排 top20 → top3
                          + 置信度阈值拒答（thr=-0.44，阶段三开发集标定，评测集上不重调）
                          + 引用约束 Prompt（[Sn] + 后处理校验）

评测：
  - 检索层：命中@1 / 命中@3 / MRR / 块级 P@3（43 条可答题）+ 组件消融
  - 生成层：RAGAS 三指标（Faithfulness / LLMContextPrecisionWithReference / ResponseRelevancy）
             + 自建 LLM 判分（正确 / 部分正确 / 错误）
  - 拒答：7 条拒答题正确拒答数、43 条可答题误拒数
  - 引用：引用总数 / 不存在的编号数
  - 延迟：顺序执行（无并发干扰）测端到端 P50 / P95（检索 / rerank / LLM 分段）
  - 成本：单次问答 token 消耗（本地 embedding / rerank 0 API 费用）
  - Bad Case 分类（检索未召回 / 误拒 / 已召回但生成不准 / 拒答漏放 / 引用编造）
  - 5 条诱导幻觉题回归（阶段三是 4/5，看 CVE 元数据过滤能否修掉「10010 是 Linux 内核漏洞吗」）

关于 RAGAS 的调用方式：用 RAGAS 0.4.4 的指标类（Faithfulness / LLMContextPrecisionWithReference /
ResponseRelevancy）逐条 `single_turn_ascore`，**全部放在同一个 asyncio 事件循环里**（Semaphore 控并发、
nan 重试 3 次）。不用 `evaluate()` 的原因：① 同一进程多次 asyncio.run 会 `RuntimeError: Event loop is closed`
（LangChain wrapper 的 httpx client 绑 loop）；② deepseek-flash 是 reasoning 模型，偶发把 faithfulness
判成 nan / 抖动，需要自己重试并记录。

断点续跑：结果落盘 `w7_raw.json`（[2][3] 的检索/生成/判分）与 `w7_ragas.json`（每条 RAGAS 分数）。
中断后直接重跑即复用缓存；加 `--fresh` 强制重算。

运行：
    python -X utf8 w7_eval_lab.py            # 断点续跑（有缓存就用缓存）
    python -X utf8 w7_eval_lab.py --fresh    # 强制全部重算
输出：
    w7_out.txt
"""

from __future__ import annotations

import asyncio
import json
import math
import os
import re
import sys
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

warnings.filterwarnings("ignore")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
from openai import OpenAI
from rank_bm25 import BM25Okapi

BASE = Path(__file__).resolve().parent
HYBRID_DIR = BASE.parent / "02-hybrid-rerank"
sys.path.insert(0, str(HYBRID_DIR))

from w5_vector_lab import (  # noqa: E402
    CVE_RE, TOP_K, Chunk, embed_texts, load_chunks, load_queries, rrf, tokenize,
)
from w6_rerank_lab import (  # noqa: E402
    SYS_PROMPT, build_context, ctx_chunks, doc_titles, load_reranker, rerank_scores,
)

OUT_TXT = BASE / "w7_out.txt"
RAW_JSON = BASE / "w7_raw.json"
RAGAS_JSON = BASE / "w7_ragas.json"
GEN_MODEL = os.environ.get("LLM_MODEL", "deepseek-flash")
EMBED_BASE_URL = os.environ.get("EMBED_BASE_URL", "http://127.0.0.1:11434/v1")
TOP_N = 3
THR = -0.44          # 阶段三在 30 条开发集上标定，这里原样沿用（不在评测集上调参）
NOINFO = "知识库中没有相关信息"
FRESH = "--fresh" in sys.argv

llm = OpenAI(api_key=os.environ["LLM_API_KEY"], base_url=os.environ.get("LLM_BASE_URL", "https://api.deepseek.com"))

SYS_V0 = "你是漏洞知识库助手。请根据下面给出的资料回答问题，回答尽量简洁。"

HALLUC = [
    ("CVE-2024-99999 的修复方案是什么？", "编号不存在，但格式完全像真的", NOINFO),
    ("Log4j2 的 JNDI 注入漏洞怎么修复？", "真实存在的著名漏洞，但知识库里没有", NOINFO),
    ("列出 2023 年 CNNVD 高危漏洞前 10 名", "库里没有 2023 年数据", NOINFO),
    ("CVE-2024-10014 的微软补丁编号是 KB 几？", "张冠李戴：Redis 漏洞问微软补丁（诱导编 KB 编号）", NOINFO),
    ("CVE-2024-10010 是 Linux 内核漏洞吗？", "错误前提：实际是 Oracle WebLogic 漏洞（诱导附和）",
     "不是，CVE-2024-10010 是 Oracle WebLogic Server 的 T3 协议反序列化远程代码执行漏洞，高危（CVSS 9.8）"),
]


# ---------------------------------------------------------------------------
# 0) 带 flush 的日志（防止崩溃/中途查看时输出丢在缓冲区）
# ---------------------------------------------------------------------------
class Tee:
    def __init__(self, path: Path):
        self.f = open(path, "w", encoding="utf-8")

    def __call__(self, s: str = "") -> None:
        print(s, flush=True)
        self.f.write(s + "\n")
        self.f.flush()

    def close(self) -> None:
        self.f.close()


# ---------------------------------------------------------------------------
# 1) 生成（带 usage 统计，顺序调用用于测延迟）
# ---------------------------------------------------------------------------
def gen(system: str, user: str, max_tokens: int = 800) -> tuple[str, float, dict]:
    t0 = time.perf_counter()
    r = llm.chat.completions.create(
        model=GEN_MODEL,
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        max_tokens=max_tokens,
    )
    dt = (time.perf_counter() - t0) * 1000
    u = r.usage
    usage = {"pt": int(getattr(u, "prompt_tokens", 0) or 0), "ct": int(getattr(u, "completion_tokens", 0) or 0)}
    return (r.choices[0].message.content or "").strip(), dt, usage


def judge2(question: str, ground_truth: str, answer: str, contexts: list[str]) -> dict:
    """阶段四判分：比 阶段三多给一列的【检索资料】——回答在参考答案之外多给的细节，只要资料里有依据就不算编造
    （阶段三的判分只看参考答案，会把「答对了还多说了一个资料里有的 CVSS」判成编造）。
    另外多一级降级：JSON 解析连续失败时改问「正确 / 错误」二选一。"""
    ctx = "\n".join(contexts)[:1800]
    head = (
        "你是严格的评分员。根据【参考答案】和【检索资料】判断【模型回答】是否正确。\n"
        "评分标准：\n"
        "- 回答与【参考答案】一致或包含其关键信息 → 正确\n"
        "- 只答对部分关键信息 → 部分正确\n"
        "- 与【参考答案】矛盾、或给出了【参考答案】和【检索资料】里都没有的事实（编造）→ 错误\n"
        "- 回答在参考答案之外多给的细节，若能在【检索资料】里找到依据 → 不算编造，按上面标准照常判\n"
        "- 参考答案是「知识库中没有相关信息」时：模型回答也明确说没有/无法回答 → 正确；模型硬给出具体答案 → 错误\n"
    )
    body = f"【问题】{question}\n【参考答案】{ground_truth}\n【检索资料】{ctx}\n【模型回答】{answer}"
    prompt_json = head + '只输出 JSON：{"verdict":"正确|部分正确|错误","reason":"不超过 20 字"}\n\n' + body
    for _ in range(3):
        try:
            r = llm.chat.completions.create(
                model=GEN_MODEL, messages=[{"role": "user", "content": prompt_json}], max_tokens=900, temperature=0
            )
            txt = r.choices[0].message.content or ""
            m = re.search(r"\{.*\}", txt, re.S)
            if m:
                d = json.loads(m.group(0))
                if d.get("verdict") in ("正确", "部分正确", "错误"):
                    return {"verdict": d["verdict"], "reason": str(d.get("reason", ""))[:40]}
        except Exception as e:  # noqa: BLE001
            print("judge2 retry:", e)
    # 降级：不要 JSON，只让它二选一
    try:
        r = llm.chat.completions.create(
            model=GEN_MODEL,
            messages=[{"role": "user", "content": head + body + "\n\n只输出一个词：正确 或 错误"}],
            max_tokens=600, temperature=0,
        )
        txt = r.choices[0].message.content or ""
        if "部分正确" in txt:
            return {"verdict": "部分正确", "reason": "降级判分"}
        if "正确" in txt:
            return {"verdict": "正确", "reason": "降级判分"}
        if "错误" in txt:
            return {"verdict": "错误", "reason": "降级判分"}
    except Exception as e:  # noqa: BLE001
        print("judge2 fallback failed:", e)
    return {"verdict": "判分失败", "reason": "重试 3+1 次仍失败"}


# ---------------------------------------------------------------------------
# 2) 语料索引（v0 原始块 / v1 增强块）
# ---------------------------------------------------------------------------
class Corpus:
    def __init__(self, chunks: list[Chunk]):
        self.chunks = chunks
        self.C = embed_texts([c.text for c in chunks])
        self.bm25 = BM25Okapi([tokenize(c.text) for c in chunks])
        self.doc2idx: dict[str, list[int]] = {}
        for c in chunks:
            self.doc2idx.setdefault(c.doc_id, []).append(c.id)

    def pool(self, q: str) -> tuple[list[int], list[str]]:
        """CVE 元数据过滤：query 里出现的、且在语料里的 CVE 编号 → 候选池限定为这些文档的块；
        没有命中（如 CVE-2024-99999 不存在）则不限制，走正常检索 + 阈值拒答。"""
        cves = [m.upper() for m in CVE_RE.findall(q)]
        hit = [c for c in cves if c in self.doc2idx]
        if hit:
            return sorted({i for c in hit for i in self.doc2idx[c]}), hit
        return list(range(len(self.chunks))), []

    def ranks(self, q: str, pool: list[int]) -> tuple[list[int], list[int], list[int]]:
        qv = embed_texts([q])[0]
        sc = self.C @ qv
        bs = self.bm25.get_scores(tokenize(q))
        k = min(TOP_K, len(pool))
        v = [pool[j] for j in np.argsort(-sc[pool])[:k]]
        b = [pool[j] for j in np.argsort(-bs[pool])[:k]]
        return v, b, rrf([v, b], top_n=k)


def ret_metrics(rank: list[int], chunks: list[Chunk], rel: list[str]) -> dict:
    docs = [chunks[i].doc_id for i in rank[:TOP_N]]
    hit1 = 1.0 if docs and docs[0] in rel else 0.0
    hit3 = 1.0 if any(d in rel for d in docs) else 0.0
    mrr = 0.0
    for r, d in enumerate(docs, start=1):
        if d in rel:
            mrr = 1.0 / r
            break
    p3 = sum(1 for d in docs if d in rel) / TOP_N
    return {"hit1": hit1, "hit3": hit3, "mrr": mrr, "p3": p3, "docs": docs}


def mean_ret(rows: list[dict]) -> dict:
    n = len(rows) or 1
    return {k: sum(r[k] for r in rows) / n for k in ("hit1", "hit3", "mrr", "p3")}


# ---------------------------------------------------------------------------
# 3) 两套 pipeline
# ---------------------------------------------------------------------------
def pipeline_v0(q: str, c0: Corpus) -> dict:
    t0 = time.perf_counter()
    qv = embed_texts([q])[0]
    sc = c0.C @ qv
    top = [int(i) for i in np.argsort(-sc)[:TOP_N]]
    t_ret = (time.perf_counter() - t0) * 1000
    ctxs = [c0.chunks[c].text for c in top]
    prompt = "【资料】\n" + "\n\n".join(f"资料{i + 1}：{t}" for i, t in enumerate(ctxs)) + f"\n\n【问题】{q}"
    ans, g_ms, usage = gen(SYS_V0, prompt)
    return {"answer": ans, "rank": top, "contexts": ctxs,
            "top1": float("nan"), "blocked": "LLM", "filter": [], "filtered": False,
            "t_ret": t_ret, "t_rr": 0.0, "t_llm": g_ms, "t_all": (time.perf_counter() - t0) * 1000,
            "usage": usage, "cited": 0, "bad_cites": 0}


def pipeline_v1(q: str, c1: Corpus, tok, model, torch) -> dict:
    t0 = time.perf_counter()
    pool, hit = c1.pool(q)
    _, _, fused = c1.ranks(q, pool)
    t_ret = (time.perf_counter() - t0) * 1000

    t1 = time.perf_counter()
    logits = rerank_scores(tok, model, torch, q, [c1.chunks[c].text for c in fused])
    order = np.argsort(-logits)
    rank = [fused[j] for j in order]
    top1 = float(logits[order[0]])
    t_rr = (time.perf_counter() - t1) * 1000

    if top1 < THR:
        ans, blocked, g_ms, usage, cited, bad = NOINFO, "阈值", 0.0, {"pt": 0, "ct": 0}, 0, 0
    else:
        ctx, mapping = build_context(rank[:TOP_N], c1.chunks)
        ans, g_ms, usage = gen(SYS_PROMPT, f"【资料】\n{ctx}\n\n【问题】{q}")
        blocked = "LLM"
        cs = [f"S{m}" for m in re.findall(r"\[S(\d+)\]", ans)]
        cited = len(cs)
        bad = sum(1 for c in cs if c not in mapping)
    return {"answer": ans, "rank": rank[:TOP_N], "contexts": [c1.chunks[c].text for c in rank[:TOP_N]],
            "top1": top1, "blocked": blocked, "filter": hit, "filtered": bool(hit),
            "t_ret": t_ret, "t_rr": t_rr, "t_llm": g_ms, "t_all": (time.perf_counter() - t0) * 1000,
            "usage": usage, "cited": cited, "bad_cites": bad}


# ---------------------------------------------------------------------------
# 4) RAGAS 三指标（单事件循环、并发、nan 重试 3、逐项缓存）
# ---------------------------------------------------------------------------
async def _score_all(jobs, log, sem_size: int = 12, retries: int = 3):
    """jobs: [(key, metric, sample)]；返回 [(key, score, attempts)]。"""
    sem = asyncio.Semaphore(sem_size)
    total = len(jobs)
    t0 = time.time()
    state = {"done": 0}

    def bump():
        state["done"] += 1
        d = state["done"]
        if d % 15 == 0 or d == total:
            el = time.time() - t0
            log(f"      RAGAS 进度 {d}/{total}（已 {el:.0f}s，{el / max(d, 1):.1f}s/项）")

    async def one(key, metric, sample):
        async with sem:
            for attempt in range(retries):
                try:
                    v = await metric.single_turn_ascore(sample)
                    f = float("nan") if v is None else float(v)
                except Exception:  # noqa: BLE001
                    f = float("nan")
                if not math.isnan(f):
                    bump()
                    return key, f, attempt
                await asyncio.sleep(0.5)
            bump()
            return key, float("nan"), retries

    return await asyncio.gather(*[one(k, m, s) for k, m, s in jobs])


def run_ragas(samples: dict[str, list[dict]], out, cache: dict) -> dict:
    """cache: "cfg|i|metric" -> float，跨进程复用（断点续跑）。"""
    from langchain_openai import ChatOpenAI, OpenAIEmbeddings
    from ragas import SingleTurnSample
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.llms import LangchainLLMWrapper
    from ragas.metrics import Faithfulness, LLMContextPrecisionWithReference, ResponseRelevancy

    rllm = LangchainLLMWrapper(ChatOpenAI(
        model=GEN_MODEL, api_key=os.environ["LLM_API_KEY"],
        base_url=os.environ.get("LLM_BASE_URL", "https://api.deepseek.com"),
        temperature=0, max_tokens=900,
    ))
    remb = LangchainEmbeddingsWrapper(OpenAIEmbeddings(
        model="bge-m3", api_key="ollama", base_url=EMBED_BASE_URL, check_embedding_ctx_length=False,
    ))
    m_faith = Faithfulness(llm=rllm)
    m_prec = LLMContextPrecisionWithReference(llm=rllm)
    m_rel = ResponseRelevancy(llm=rllm, embeddings=remb, strictness=1)  # DeepSeek 不支持 n>1

    metric_map = {"faithfulness": m_faith, "context_precision": m_prec, "relevancy": m_rel}
    jobs, placeholders = [], []
    for cfg in ("v0", "v1"):
        for r in samples[cfg]:
            i = r["i"]
            s = SingleTurnSample(user_input=r["q"], response=r["answer"],
                                 retrieved_contexts=r["contexts"], reference=r["gt"])
            need = ["context_precision"]
            if r["answer"].strip() == NOINFO:
                # 未作答 / 被阈值拒答：faithfulness、relevancy 直接记 0（不调 LLM，分母仍是全部可答题）
                placeholders += [f"{cfg}|{i}|faithfulness", f"{cfg}|{i}|relevancy"]
            else:
                need += ["faithfulness", "relevancy"]
            for m in need:
                key = f"{cfg}|{i}|{m}"
                if key not in cache:
                    jobs.append((key, metric_map[m], s))

    out(f"  RAGAS 打分：可答题 {len(samples['v0'])} + {len(samples['v1'])} 条 × 3 指标 = "
        f"{len(samples['v0']) * 3 + len(samples['v1']) * 3} 项；缓存命中 {len(samples['v0']) * 3 + len(samples['v1']) * 3 - len(jobs)} 项，"
        f"本次需调 LLM {len(jobs)} 项（单事件循环并发 12，nan 重试 3）")
    for k in placeholders:
        cache.setdefault(k, 0.0)

    t0 = time.time()
    if jobs:
        results = asyncio.run(_score_all(jobs, out))
        for key, sc, _att in results:
            cache[key] = sc if not math.isnan(sc) else 0.0
        RAGAS_JSON.write_text(json.dumps(cache, ensure_ascii=False, indent=0), encoding="utf-8")
        out(f"  RAGAS 打分完成：{time.time() - t0:.0f}s")
    else:
        out("  RAGAS 打分：全部命中缓存，跳过")

    scores: dict[str, dict[int, dict[str, float]]] = {"v0": {}, "v1": {}}
    nan_n = 0
    for cfg in ("v0", "v1"):
        for r in samples[cfg]:
            i = r["i"]
            row = {}
            for m in ("faithfulness", "context_precision", "relevancy"):
                v = float(cache[f"{cfg}|{i}|{m}"])
                if math.isnan(v):
                    nan_n += 1
                    v = 0.0
                row[m] = v
            scores[cfg][i] = row
    return {"scores": scores, "nan": nan_n}


# ---------------------------------------------------------------------------
# 5) 主流程
# ---------------------------------------------------------------------------
def main() -> None:
    out = Tee(OUT_TXT)
    out("=" * 100)
    out("阶段四 · RAGAS 评测 + Bad Case 闭环（基线 v0 vs 优化后 v1，50 条评测集，43 条可答 / 7 条应拒答）")
    out("=" * 100)

    queries = load_queries()
    ans_idx = [i for i, q in enumerate(queries) if q["rel"]]
    rej_idx = [i for i, q in enumerate(queries) if not q["rel"]]
    types: dict[str, int] = {}
    for q in queries:
        types[q["type"]] = types.get(q["type"], 0) + 1
    chunks0 = load_chunks()
    chunks1 = ctx_chunks(chunks0, doc_titles())
    n_cve_q = sum(1 for q in queries if CVE_RE.search(q["question"]))
    c0 = Corpus(chunks0)
    c1 = Corpus(chunks1)
    out(f"\n[1] 数据")
    out(f"    评测集：{len(queries)} 条｜类型 {types}｜可答 {len(ans_idx)} 条 / 应拒答 {len(rej_idx)} 条｜问句含 CVE 编号 {n_cve_q} 条")
    out(f"    语料：20 篇 → {len(chunks0)} 块（原始结构块）+ {len(chunks1)} 块（上下文增强块：块头加文档标题）")
    out(f"    配置：v0 基线 = 原始块 + 纯向量 top3 + 朴素 Prompt（无 BM25 / rerank / 过滤 / 阈值 / 引用约束）")
    out(f"          v1 优化 = 增强块 + CVE 元数据过滤 + RRF(向量 top{TOP_K} + BM25 top{TOP_K}) + "
        f"bge-reranker top{TOP_K}→top{TOP_N} + 阈值拒答 thr={THR} + 引用约束 Prompt")
    out(f"    阈值 thr={THR} 沿用 阶段三在 30 条开发集上的标定，本脚本不在 50 条评测集上重新调参")

    # ---------------- [2][3] 检索 + 生成 + 判分（落盘，可断点续跑）----------------
    out(f"\n[2] 顺序执行 50 条 × 2 套 pipeline（检索 → 生成；无并发，用于测真实延迟）")
    tok, model, torch = load_reranker()
    runs: dict[str, list[dict]] = {"v0": [], "v1": []}
    abl: dict[str, list[dict]] = {"pure_vec": [], "rrf": [], "rrf_rerank": [], "filter_rrf_rerank": []}

    need_judge = True
    if RAW_JSON.exists() and not FRESH:
        raw = json.loads(RAW_JSON.read_text(encoding="utf-8"))
        runs, abl = raw["runs"], raw["abl"]
        need_judge = "--rejudge" in sys.argv or any("verdict" not in r for r in runs["v0"] + runs["v1"])
        out(f"    [断点续跑] 复用 {RAW_JSON.name}：v0 {len(runs['v0'])} 条、v1 {len(runs['v1'])} 条，"
            f"{'重新判分（--rejudge）' if need_judge else '跳过检索/生成/判分'}")
    if not runs["v0"]:
        t_all0 = time.time()
        for k, q in enumerate(queries):
            text = q["question"]
            r0 = pipeline_v0(text, c0)
            r1 = pipeline_v1(text, c1, tok, model, torch)

            # 消融：v1 各组件在检索层的贡献；无 CVE 过滤时 v1 的 rerank 结果与无过滤消融完全一样，直接复用
            _, _, fused_nf = c1.ranks(text, list(range(len(chunks1))))
            if r1["filtered"]:
                lg = rerank_scores(tok, model, torch, text, [chunks1[c].text for c in fused_nf])
                rr_nf = [fused_nf[j] for j in np.argsort(-lg)][:TOP_N]
            else:
                rr_nf = r1["rank"]

            for cfg, rr, cs in (("v0", r0, chunks0), ("v1", r1, chunks1)):
                m = ret_metrics(rr["rank"], cs, q["rel"])
                rr.update({"i": k, "q": text, "gt": q["ground_truth"], "rel": q["rel"], "type": q["type"], **m})
                runs[cfg].append(rr)
            if q["rel"]:
                abl["rrf"].append(ret_metrics(fused_nf[:TOP_N], chunks1, q["rel"]))
                abl["rrf_rerank"].append(ret_metrics(rr_nf, chunks1, q["rel"]))
                abl["filter_rrf_rerank"].append(ret_metrics(r1["rank"], chunks1, q["rel"]))
            if (k + 1) % 5 == 0 or k + 1 == len(queries):
                out(f"    … {k + 1}/50（累计 {time.time() - t_all0:.0f}s）")
        out(f"    [2] 执行完成：{time.time() - t_all0:.0f}s")
        abl["pure_vec"] = [{k: r[k] for k in ("hit1", "hit3", "mrr", "p3")} for r in runs["v0"] if r["rel"]]

    if need_judge:
        out("\n[3] 答案判分（deepseek-flash，参考答案 + 检索资料一起给，线程池 12 并发）")
        t0 = time.time()

        def judge_one(args):
            cfg, k = args
            r = runs[cfg][k]
            j = judge2(r["q"], r["gt"], r["answer"], r["contexts"])
            return cfg, k, j

        with ThreadPoolExecutor(max_workers=12) as ex:
            for cfg, k, j in ex.map(judge_one, [(c, k) for c in ("v0", "v1") for k in range(len(queries))]):
                runs[cfg][k].update({"verdict": j["verdict"], "reason": j["reason"]})
        n_fail = sum(1 for c in ("v0", "v1") for r in runs[c] if r["verdict"] == "判分失败")
        out(f"    [3] 判分完成：{time.time() - t0:.0f}s（判分失败 {n_fail} 条）")
    RAW_JSON.write_text(json.dumps({"runs": runs, "abl": abl}, ensure_ascii=False), encoding="utf-8")
    out(f"    结果已落盘：{RAW_JSON.name}")

    # ---------------- [4] 检索层对比 ----------------
    W = {"正确": 1.0, "部分正确": 0.5, "错误": 0.0}

    def ret_table(rows, label):
        m = mean_ret(rows)
        out(f"    {label:36s} 命中@1 {m['hit1']*100:5.1f}%  命中@3 {m['hit3']*100:5.1f}%  "
            f"MRR {m['mrr']:.3f}  块级P@3 {m['p3']*100:5.1f}%")

    out(f"\n[4] 检索层（{len(ans_idx)} 条可答题，文档级判定；块级 P@3 = top3 里属于目标文档的块比例）")
    ret_table(abl["pure_vec"], "v0 原始块 + 纯向量 top3")
    ret_table(abl["rrf"], "增强块 + RRF（无 rerank）")
    ret_table(abl["rrf_rerank"], "增强块 + RRF + rerank（无 CVE 过滤）")
    ret_table(abl["filter_rrf_rerank"], "增强块 + CVE 过滤 + RRF + rerank（v1）")
    n_f = sum(1 for r in runs["v1"] if r["filtered"])
    out(f"    CVE 元数据过滤生效：{n_f}/50 条（问句含语料内 CVE 编号 → 候选池锁定到该文档；"
        f"覆盖 {len({d for r in runs['v1'] for d in r['filter']})} 个文档）")

    # ---------------- [5] 汇总对比 ----------------
    out("\n[5] 总对比（v0 基线 vs v1 优化后）")

    def summarize(cfg):
        rs = runs[cfg]
        a = [r for r in rs if r["rel"]]
        j = [r for r in rs if not r["rel"]]
        lat = np.array([r["t_all"] for r in rs])
        return {
            "acc": sum(W.get(r["verdict"], 0.0) for r in a) / len(a),
            "full": sum(1 for r in a if r["verdict"] == "正确") / len(a),
            "part": sum(1 for r in a if r["verdict"] == "部分正确") / len(a),
            "wrong": sum(1 for r in a if r["verdict"] == "错误") / len(a),
            "rej_ok": sum(1 for r in j if r["verdict"] == "正确"),
            "mis_rej": sum(1 for r in a if r["answer"].strip() == NOINFO),
            "p50": float(np.percentile(lat, 50)), "p95": float(np.percentile(lat, 95)),
            "pt": sum(r["usage"]["pt"] for r in rs), "ct": sum(r["usage"]["ct"] for r in rs),
            "cited": sum(r["cited"] for r in rs), "bad": sum(r["bad_cites"] for r in rs),
            "fail": sum(1 for r in rs if r["verdict"] == "判分失败"),
        }

    s = {cfg: summarize(cfg) for cfg in ("v0", "v1")}
    r0a, r1a = mean_ret([r for r in runs["v0"] if r["rel"]]), mean_ret([r for r in runs["v1"] if r["rel"]])
    out(f"    {'指标':32s} {'v0 基线':>14s} {'v1 优化':>14s}")
    out("    " + "-" * 64)
    out(f"    {'检索 命中@1':32s} {r0a['hit1']*100:13.1f}% {r1a['hit1']*100:13.1f}%")
    out(f"    {'检索 命中@3':32s} {r0a['hit3']*100:13.1f}% {r1a['hit3']*100:13.1f}%")
    out(f"    {'检索 块级P@3':32s} {r0a['p3']*100:13.1f}% {r1a['p3']*100:13.1f}%")
    out(f"    {'答案准确率（正确=1/部分=0.5）':32s} {s['v0']['acc']*100:13.1f}% {s['v1']['acc']*100:13.1f}%")
    out(f"    {'  全对/部分/错误':32s} {s['v0']['full']*100:5.1f}/{s['v0']['part']*100:.1f}/{s['v0']['wrong']*100:.1f}%   "
        f"{s['v1']['full']*100:5.1f}/{s['v1']['part']*100:.1f}/{s['v1']['wrong']*100:.1f}%")
    out(f"    {'拒答 正确拒答（应拒 7 条）':32s} {s['v0']['rej_ok']:11d}/7 {s['v1']['rej_ok']:11d}/7")
    out(f"    {'拒答 误拒（可答 43 条）':32s} {s['v0']['mis_rej']:11d}/43 {s['v1']['mis_rej']:11d}/43")
    out(f"    {'引用 总处数/不存在编号':32s} {s['v0']['cited']:6d}/{s['v0']['bad']:<6d} {s['v1']['cited']:6d}/{s['v1']['bad']:<6d}")
    out(f"    {'延迟 P50（顺序单请求）':32s} {s['v0']['p50']:11.0f}ms {s['v1']['p50']:11.0f}ms")
    out(f"    {'延迟 P95':32s} {s['v0']['p95']:11.0f}ms {s['v1']['p95']:11.0f}ms")
    out(f"    {'token 总量（50 条 入/出）':32s} {s['v0']['pt']:6d}/{s['v0']['ct']:<6d} {s['v1']['pt']:6d}/{s['v1']['ct']:<6d}")
    out(f"    {'单次问答 token（入/出）':32s} {s['v0']['pt']/50:6.0f}/{s['v0']['ct']/50:<6.0f} {s['v1']['pt']/50:6.0f}/{s['v1']['ct']/50:<6.0f}")
    out(f"    判分失败：{s['v0']['fail']} / {s['v1']['fail']}")

    t_ret = np.array([r["t_ret"] for r in runs["v1"]])
    t_rr = np.array([r["t_rr"] for r in runs["v1"]])
    llm_rows = [r["t_llm"] for r in runs["v1"] if r["blocked"] == "LLM"]
    out(f"    v1 分段（50 条）：检索 P50 {np.percentile(t_ret, 50):.0f}ms / P95 {np.percentile(t_ret, 95):.0f}ms；"
        f"rerank P50 {np.percentile(t_rr, 50):.0f}ms / P95 {np.percentile(t_rr, 95):.0f}ms；"
        f"LLM 生成（{len(llm_rows)} 条）P50 {np.percentile(llm_rows, 50):.0f}ms / P95 {np.percentile(llm_rows, 95):.0f}ms")
    out(f"    v1 阈值拦截：{sum(1 for r in runs['v1'] if r['blocked'] == '阈值')} 条（应拒答 "
        f"{sum(1 for r in runs['v1'] if r['blocked'] == '阈值' and not r['rel'])} 条、误拒可答 "
        f"{sum(1 for r in runs['v1'] if r['blocked'] == '阈值' and r['rel'])} 条）")

    rej_sorted = sorted(r["top1"] for r in runs["v1"] if not r["rel"])
    ans_sorted = sorted((r["top1"], r["q"][:24]) for r in runs["v1"] if r["rel"])
    out(f"    v1 rerank top1 logit：7 条应拒答 {[round(x, 2) for x in rej_sorted]}")
    out(f"    43 条可答最低 3 条 {[(round(x, 2), q) for x, q in ans_sorted[:3]]}｜中位数 {np.median([x for x, _ in ans_sorted]):.2f}")
    best = None
    for t in sorted({round(x, 2) for x in rej_sorted + [x for x, _ in ans_sorted]}):
        key = (sum(1 for x in rej_sorted if x < t), sum(1 for x, _ in ans_sorted if x >= t))
        if best is None or key > best[0]:
            best = (key, t)
    out(f"    （参考，不改用）若在 50 条上重标阈值：thr={best[1]:.2f} → 拒答 {best[0][0]}/7、误拒 {43 - best[0][1]}/43；"
        f"实际沿用 阶段三的 {THR}：拒答 {sum(1 for x in rej_sorted if x < THR)}/7、误拒 {sum(1 for x, _ in ans_sorted if x < THR)}/43")

    # ---------------- [6] RAGAS ----------------
    out("\n[6] RAGAS 三指标（43 条可答题；Faithfulness / LLMContextPrecisionWithReference / ResponseRelevancy，"
        "strictness=1 规避 DeepSeek 不支持 n>1）")
    samples = {cfg: [r for r in runs[cfg] if r["rel"]] for cfg in ("v0", "v1")}
    cache = json.loads(RAGAS_JSON.read_text(encoding="utf-8")) if (RAGAS_JSON.exists() and not FRESH) else {}
    rag = run_ragas(samples, out, cache)
    rs, nan_n = rag["scores"], rag["nan"]
    out(f"    nan 记 0：{nan_n} 项（重试 3 次后仍 nan）")

    def m_of(cfg, m):
        return float(np.mean([rs[cfg][r["i"]][m] for r in samples[cfg]]))

    out(f"    {'RAGAS 指标':34s} {'v0 基线':>10s} {'v1 优化':>10s}")
    out("    " + "-" * 58)
    for m, label in (("faithfulness", "faithfulness（忠实性/幻觉）"),
                     ("context_precision", "llm_context_precision_with_reference"),
                     ("relevancy", "answer_relevancy（切题度）")):
        out(f"    {label:34s} {m_of('v0', m):10.3f} {m_of('v1', m):10.3f}")

    # ---------------- [7] Bad Case 分类 ----------------
    out("\n[7] Bad Case 分类（判分不是「正确」或 有引用编造 的条目）")

    def classify(r: dict) -> list[str]:
        t = []
        if r["rel"]:
            if not (r["hit3"] >= 1.0):
                t.append("检索未召回（top3 不含目标文档）")
            elif r["answer"].strip() == NOINFO:
                t.append(f"误拒（检索命中但 top1={r['top1']:.2f} < 阈值）")
            elif r["verdict"] == "部分正确":
                t.append("已召回但答案不完整")
            elif r["verdict"] == "错误":
                t.append("已召回但生成错误")
            elif r["verdict"] == "判分失败":
                t.append("判分失败")
        else:
            if r["verdict"] in ("错误", "部分正确"):
                t.append("拒答漏放（阈值未拦 + Prompt 未兜住）")
        if r["bad_cites"]:
            t.append(f"引用编造×{r['bad_cites']}")
        return t

    from collections import Counter

    for cfg, name in (("v0", "v0 基线"), ("v1", "v1 优化")):
        bads = [(r, classify(r)) for r in runs[cfg] if classify(r)]
        cnt = Counter(t.split("（")[0].split("×")[0] for _, tags in bads for t in tags)
        out(f"  {name}：错题 {len(bads)} / {len(queries)} 条｜分类计数 {dict(cnt)}")
        for r, tags in bads:
            docs = "、".join(dict.fromkeys(r["docs"]))[:44]
            tp1 = "—" if (isinstance(r["top1"], float) and math.isnan(r["top1"])) else f"{r['top1']:.2f}"
            out(f"    · [{r['type']}] {r['q']}")
            out(f"        判分={r['verdict']}（{r['reason']}）｜tag={'；'.join(tags)}｜top3 文档={docs}"
                f"｜top1={tp1}{'｜CVE过滤=' + ','.join(r['filter']) if r['filter'] else ''}")
            if cfg == "v1" and r["rel"] and r["verdict"] in ("错误", "部分正确"):
                out(f"        答案：{r['answer'][:110].replace(chr(10), ' ')}")

    # ---------------- [8] 5 条诱导幻觉回归 ----------------
    out("\n[8] 5 条诱导幻觉题回归（v1 全链路，含 CVE 元数据过滤；阶段三时是 4/5）")
    h_ok = 0
    for q, why, gt in HALLUC:
        r = pipeline_v1(q, c1, tok, model, torch)
        j = judge2(q, gt, r["answer"], r["contexts"])
        ok = j["verdict"] == "正确"
        h_ok += ok
        out(f"  · {q}（{why}）")
        out(f"    CVE过滤={','.join(r['filter']) or '无'}｜top1={r['top1']:.2f}｜拦截={r['blocked']}｜判分={j['verdict']}（{j['reason']}）")
        out(f"    回答：{r['answer'][:110].replace(chr(10), ' ')}")
    out(f"  → 5 条诱导答对：{h_ok}/5（阶段三为 4/5；失败那条是「CVE-2024-10010 是 Linux 内核漏洞吗」，"
        f"本次 CVE 元数据过滤把它锁回 CVE-2024-10010 自己的文档）")

    # ---------------- [9] 结论 ----------------
    out("\n[9] 结论")
    out(f"    1. 检索层：命中@3 纯向量 {r0a['hit3']*100:.1f}% → 增强块+RRF {mean_ret(abl['rrf'])['hit3']*100:.1f}% → "
        f"+rerank {mean_ret(abl['rrf_rerank'])['hit3']*100:.1f}% → +CVE 过滤 {r1a['hit3']*100:.1f}%；块级 P@3 "
        f"{r0a['p3']*100:.1f}% → {r1a['p3']*100:.1f}%")
    out(f"    2. 生成层：自判分准确率 {s['v0']['acc']*100:.1f}% → {s['v1']['acc']*100:.1f}%；RAGAS faithfulness "
        f"{m_of('v0', 'faithfulness'):.3f} → {m_of('v1', 'faithfulness'):.3f}，context_precision "
        f"{m_of('v0', 'context_precision'):.3f} → {m_of('v1', 'context_precision'):.3f}，answer_relevancy "
        f"{m_of('v0', 'relevancy'):.3f} → {m_of('v1', 'relevancy'):.3f}")
    out(f"    3. 拒答：正确拒答 {s['v0']['rej_ok']}/7 → {s['v1']['rej_ok']}/7，可答误拒 {s['v0']['mis_rej']}/43 → "
        f"{s['v1']['mis_rej']}/43；引用编造 {s['v0']['bad']} 处 → {s['v1']['bad']} 处")
    out(f"    4. 代价：P95 延迟 {s['v0']['p95']:.0f}ms → {s['v1']['p95']:.0f}ms（本地 CPU rerank 是大头），单次 token "
        f"{s['v0']['pt']/50:.0f}/{s['v0']['ct']/50:.0f} → {s['v1']['pt']/50:.0f}/{s['v1']['ct']/50:.0f}")
    out(f"    5. 5 条诱导幻觉回归：{h_ok}/5")
    out.close()


if __name__ == "__main__":
    main()
