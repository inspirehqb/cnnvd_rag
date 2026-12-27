# 术语表

| 缩写 | 全称 | 中文说明 |
|---|---|---|
| RAG | Retrieval-Augmented Generation | 检索增强生成：先检索资料再让模型依据资料作答 |
| RAGAS | Retrieval Augmented Generation Assessment | 检索增强生成评测框架（ faithfulness / context_precision / answer_relevancy 三指标） |
| BM25 | Best Matching 25 | 经典关键词相关性打分算法（基于词频与文档频率） |
| RRF | Reciprocal Rank Fusion | 倒数排名融合，按排名而非分数合并多路召回，公式 Σ 1/(k+rank) |
| CVE | Common Vulnerabilities and Exposures | 通用漏洞披露编号，如 CVE-2024-12345 |
| CNNVD | China National Vulnerability Database | 国家信息安全漏洞库 |
| CVSS | Common Vulnerability Scoring System | 通用漏洞评分系统，0~10 分 |
| MRR | Mean Reciprocal Rank | 平均倒数排名，衡量首个正确结果排名的均值 |
| P@3 | Precision@3 | 前 3 条候选里属于目标文档的块占比 |
| HNSW | Hierarchical Navigable Small World | 分层近邻图向量索引 |
| P95 | 95th Percentile | 第 95 百分位延迟 |
| LLM | Large Language Model | 大语言模型 |
| API | Application Programming Interface | 应用程序接口 |
| CPU / GPU | Central / Graphics Processing Unit | 中央处理器 / 图形处理器 |
| Prompt | — | 提示词 |
| Faithfulness | — | 忠实度：答案有多少内容被检索资料支持 |
| Context Precision | — | 上下文精度：有用资料是否排在前面 |
| Answer Relevancy | — | 答案相关性：答案是否切题 |
| logit | — | 模型输出的原始打分（未归一化），此处用作 rerank 置信度 |
| 消融实验 | Ablation Study | 逐个去掉/加入组件，看单项增益 |
| Bad Case | — | 未达标样本，分类后回流进评测集防回归 |
