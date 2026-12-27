# code/ 三个实验包（按顺序跑）

每个脚本都会把结论写到同目录的 `w*_out.txt`，先看输出再改代码。

| 目录 | 对应阶段 | 做什么 | 产物 |
|---|---|---|---|
| `01-mini-rag/` | 阶段一 | 解析 → 分块（10 组策略对比）→ embedding → 检索 → 生成 | `w4_out.txt` |
| `02-hybrid-rerank/` | 阶段二 | pgvector + BM25 + RRF 混合检索 | `w5_out.txt` |
| `02-hybrid-rerank/` | 阶段三 | rerank + 阈值拒答 + 引用校验 + 诱导幻觉回归 | `w6_out.txt` |
| `03-eval/` | 阶段四 | 50 条评测集：v0 vs v1、RAGAS 三指标、消融、Bad Case 分类 | `w7_out.txt`、`w7_ragas.json`、`w7_raw.json` |

## 运行

```bash
pip install -r requirements.txt
cp .env.example .env              # 填 LLM_API_KEY
ollama pull bge-m3                # embedding：Ollama 本地 1024 维

python code/01-mini-rag/w4_chunk_lab.py
python code/02-hybrid-rerank/w5_vector_lab.py
python code/02-hybrid-rerank/w6_rerank_lab.py
python code/03-eval/w7_eval_lab.py
```

`w7_eval_lab.py` 支持断点续跑：检索/生成/判分落 `w7_raw.json`，RAGAS 分数落 `w7_ragas.json`；加 `--fresh` 全部重算。

## 依赖的本地服务

- **Ollama**：`bge-m3`（embedding，1024 维），端点由 `EMBED_BASE_URL` 指定，默认 `http://127.0.0.1:11434/v1`。
- **pgserver**：自带 PostgreSQL 16.2 + pgvector 0.6.2，不需要单独装数据库；数据目录由 `RAG_PGDATA` 指定（**纯英文路径**）。
- **reranker**：`bge-reranker-base`（transformers，本地 CPU）；默认从 Hugging Face 拉取，离线环境设 `RERANK_MODEL_DIR` 指向本地目录。

## 评测集字段

`data/eval_questions.csv`：`question` / `ground_truth` / `relevant_source`（目标文档 doc_id）/ `type`（精确查询 / 语义查询 / 汇总 / 拒答）。
