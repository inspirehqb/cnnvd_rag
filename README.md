# cnnvd_rag · 漏洞知识问答 RAG 全链路实验台

一个**可复现、带评测**的 RAG（Retrieval-Augmented Generation，检索增强生成）项目：把漏洞公告做成分块可溯源的知识库，答案必须带 `[Sn]` 引用、能追到原文块，库外问题明确拒答。重点不在「搭个问答」，而在**每一个设计选择都用同一份 50 条评测集量化过**：基线 v0 → 优化 v1，每个组件都能单独拆出来看增益。

- 语料：20 篇样例公告（12 篇 CVE 公告 + 8 篇 RAG 知识），88 个块。**教学用虚构样例**，字段按漏洞公告结构整理，不是真实漏洞库快照。
- 评测集：50 条（43 条可答 + 7 条应拒答），带参考答案与目标文档。
- 生成模型：`deepseek-flash`（OpenAI 兼容接口）；embedding 用本地 `bge-m3`（Ollama，1024 维）；rerank 用本地 CPU `bge-reranker-base`（278M，cross-encoder）——本地两段零 API 费用。

---

## 1. 结果速览（同一评测集，基线 v0 vs 优化 v1）

| 指标 | v0 基线 | v1 全链路 |
|---|---|---|
| RAGAS faithfulness（忠实度） | 0.888 | **0.913** |
| RAGAS context_precision（上下文精度） | 0.556 | **0.907** |
| RAGAS answer_relevancy（答案相关性） | 0.626 | **0.817** |
| 自建判分准确率（答对占比） | 64.0% | **90.7%** |
| 检索 命中@1 / 块级 P@3 | 67.4% / 59.7% | **88.4% / 86.8%** |
| 应拒答题正确拒答 | 7/7 | 7/7（阈值拦 6 + Prompt 兜 1） |
| 可答题误拒 | 0/43 | 2/43（拒答召回优先的代价） |
| 引用编造 | — | **88 处引用 0 编造** |
| 错题数 | 19 条 | **5 条**（全是跨 5~7 文档的汇总型） |
| 5 条诱导幻觉题 | — | 5/5 |
| P95 延迟 | 1,627 ms | 3,237 ms（rerank CPU 2,437 + LLM 1,093） |
| 单次问答 token | 269 入 / 154 出 | 370 入 / 84 出 |

> v0 = 原始结构块 + 纯向量 top3 + 朴素 Prompt；v1 = 上下文增强块 + CVE 编号元数据过滤 + RRF 混合检索 + rerank + 阈值拒答 + 引用约束。
> 原始输出见 `code/03-eval/w7_out.txt`。

**检索层消融**（43 条可答题，命中@1 / 命中@3 / MRR / 块级 P@3）：

| 配置 | 命中@1 | 命中@3 | MRR | 块级 P@3 |
|---|---|---|---|---|
| 纯向量 | 67.4% | 90.7% | 0.783 | 59.7% |
| + 上下文增强块 + RRF | 86.0% | 90.7% | 0.884 | 76.7% |
| + rerank | 88.4% | 90.7% | 0.891 | 76.0% |
| + CVE 元数据过滤 | 88.4% | 90.7% | 0.891 | **86.8%** |

---

## 2. 链路

```mermaid
flowchart TD
    Q[用户问题] --> F{含语料内 CVE 编号?}
    F -- 是 --> L[候选池锁定到该文档的块]
    F -- 否 --> H
    L --> H[RRF 混合检索: 向量 top20 + BM25 top20]
    H --> R[rerank: bge-reranker-base top20 → top3]
    R --> T{top1 logit < -0.44?}
    T -- 是 --> N[直接拒答: 知识库中没有相关信息]
    T -- 否 --> G[生成: 引用约束 Prompt, 关键句标 Sn]
    G --> V[后处理校验: 编号必须落在给定集合内]
    V --> A[答案 + 引用溯源]
```

离线部分：解析 → 结构分块（按 `##` 切，<40 字短节并入上一节，88 块，带 `doc_id / cve / severity` 元数据）→ 上下文增强块（块首加一行文档标题）→ embedding 落盘缓存 → pgvector `vector(1024)` + HNSW(`vector_cosine_ops`, m=16, ef_construction=64) + `WHERE` 元数据过滤。

## 3. 快速开始

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                                   # 填 LLM_API_KEY

# embedding 走本地 Ollama
ollama pull bge-m3

# 按顺序跑，每步都会把结果写到同目录的 w*_out.txt
python code/01-mini-rag/w4_chunk_lab.py            # 10 组分块策略对比
python code/02-hybrid-rerank/w5_vector_lab.py      # pgvector + BM25 + RRF
python code/02-hybrid-rerank/w6_rerank_lab.py      # rerank + 阈值拒答 + 引用校验 + 诱导幻觉
python code/03-eval/w7_eval_lab.py                 # 50 条评测 + RAGAS 三指标 + 消融 + Bad Case 分类
```

环境变量（见 `.env.example`）：`LLM_API_KEY`、`LLM_BASE_URL`、`LLM_MODEL`、`EMBED_BASE_URL`、`RAG_PGDATA`、`RERANK_MODEL_DIR`。

注意：`RAG_PGDATA`（pgserver 数据目录）**必须是纯英文路径**，路径含中文会让 `postmaster.pid` 读取出错；rerank 模型首次会从 Hugging Face 拉取，离线环境请设 `RERANK_MODEL_DIR` 指向本地目录。

## 4. 关键取舍

| 组件 | 选型 | 为什么不用别的 |
|---|---|---|
| 向量库 | pgvector（pgserver 自带 PG 16.2 + pgvector 0.6.2） | 业务数据本来就在 PG / ES，一个库就能做「向量 + WHERE 元数据过滤」；实测与 Qdrant 本地模式 top5 30/30 一致，小规模零差异，选运维成本低的 |
| 关键词路 | BM25（rank_bm25 + jieba，CVE 编号先用正则整体抠出再分词） | 编号/型号语义信息几乎为 0，纯向量会挂；BM25 分数无上界、余弦有界，所以融合用 RRF 排名融合而不是分数加权 |
| Rerank | bge-reranker-base，本地 CPU | 召回求全不求准；cross-encoder 性价比最高。踩过的坑：**块被切碎时 rerank 反而变差**（命中@1 84.6%→76.9%），先加「上下文增强块」补标题再 rerank 才恢复 |
| 拒答 | rerank top1 logit < -0.44 直接拒答 + Prompt 兜底 | 用同分布 logit 当置信度；阈值在 30 条开发集标定，评测集上不重调。7 条应拒答阈值拦 6 条，剩 1 条靠 Prompt 兜住 → 0 漏放；代价是误拒 2/43 |
| 精确编号 | CVE 元数据过滤（正则 → 锁定文档） | 元数据只做过滤、不做语义排序：「CVE-2024-10010 是 Linux 内核漏洞吗」会被「Linux 内核」语义词压掉编号，过滤后锁回正确文档 → 5 条诱导题 5/5；不在语料里的编号不触发过滤，交给阈值拒答 |
| 评测 | RAGAS 0.4.4 三指标 + 自建判分 + 拒答/引用/延迟/成本 | RAGAS 评「是否忠实上下文 / 相关块是否排前 / 是否切题」，自建判分给业务口径的「答对没」。用 `single_turn_ascore` 逐条打分而不是 `evaluate()`：同一进程多次 `asyncio.run` 会 `Event loop is closed`，且判官模型偶发判 `nan`，需要重试并计数；`ResponseRelevancy(strictness=1)` 规避不支持 `n>1` |

## 5. 已知局限

1. **没有 HTTP 接口、未容器化**：全是实验脚本直调函数；容器编排方案只有设计、没实跑；
2. **语料只有 20 篇 / 88 块**，且是虚构样例：结论是流程与方法的验证，不是对真实漏洞库效果的承诺；
3. **还剩 5 条错题**，全是跨 5~7 文档的汇总型问题，top3 放不下；
4. **误拒 2/43**：开放问句（如「知识库里有哪些漏洞？」）top1 分数低被阈值拦掉；
5. **CPU 上 rerank 慢**：P95 3,237 ms 里 2,437 ms 是 rerank，要压延迟得上 GPU / 换小模型 / 蒸馏；
6. **RAGAS 判官与生成是同一模型 0.7 温度**：只用于版本间对比，不拿绝对值跟别人比；
7. **引用溯源只有 S→chunk_id 映射**，没做前端跳原文页面。

## 6. 目录

```
.
├── code/
│   ├── 01-mini-rag/         阶段一 · 文档解析与分块
│   ├── 02-hybrid-rerank/    阶段二 · 向量库 + BM25 + RRF；阶段三 · Rerank + 拒答 + 引用
│   └── 03-eval/             阶段四 · 50 条评测 + RAGAS + 消融；w7_ragas.json / w7_raw.json 为断点续跑缓存
├── data/
│   ├── docs/                20 篇样例语料（88 块）
│   ├── eval_questions.csv   50 条评测集（question / ground_truth / relevant_source / type）
│   └── make_corpus.py       语料生成脚本
├── docs/
│   ├── experiment-notes/    四份实验笔记（数字、踩坑、结论）
│   └── GLOSSARY.md          术语表
└── requirements.txt
```

## 7. 术语表（缩写全称 + 中文）

| 缩写 | 全称 | 中文说明 |
|---|---|---|
| RAG | Retrieval-Augmented Generation | 检索增强生成：先检索资料再让模型作答 |
| RAGAS | Retrieval Augmented Generation Assessment | 检索增强生成评测框架 |
| BM25 | Best Matching 25 | 经典关键词相关性打分算法 |
| RRF | Reciprocal Rank Fusion | 倒数排名融合，按名次而非分数合并多路召回 |
| CVE | Common Vulnerabilities and Exposures | 通用漏洞披露编号 |
| CNNVD | China National Vulnerability Database | 国家信息安全漏洞库 |
| MRR | Mean Reciprocal Rank | 平均倒数排名 |
| P@3 | Precision@3 | 前 3 条里属于目标文档的块占比 |
| HNSW | Hierarchical Navigable Small World | 分层近邻图向量索引 |
| P95 | 95th Percentile | 第 95 百分位延迟 |
| SSE | Server-Sent Events | 服务器推送事件流 |

## License

MIT
