"""生成 20 篇 CNNVD 样例语料（虚构数据）→ data/docs/*.md

运行：python make_corpus.py
产物：docs/vuln_*.md（12 篇漏洞公告）+ docs/rag_*.md（8 篇 RAG 基础知识），共 20 篇
设计：
- 漏洞公告统一按「基本信息 / 影响范围 / 危害等级 / 漏洞描述与利用方式 / 修复方案」分节，方便对比"按结构切"和"固定长度切"
- 每篇都带 CVE 编号（精确匹配型查询的考点），RAG 文档不带编号（语义型查询的考点）
"""

from __future__ import annotations

from pathlib import Path

OUT = Path(__file__).resolve().parent / "docs"

VULNS = [
    dict(
        cve="CVE-2024-12345", title="Microsoft Windows SMB 服务远程代码执行漏洞",
        severity="高危", cvss="9.8", published="2024-03-12", vendor="Microsoft",
        affected="Windows Server 2019、Windows Server 2022（均含桌面体验版）",
        component="SMBv3 服务（srv2.sys）",
        desc="Windows SMB 服务在处理特制 SMBv3 压缩数据包时存在整数溢出，攻击者可构造恶意请求触发远程代码执行。该漏洞无需用户认证、无需交互，可被网络上的未认证攻击者直接利用，风险极高，常被用于内网横向移动。",
        exploit="未经身份认证的远程攻击者向目标 445 端口发送特制的 SMBv3 压缩消息即可触发；公开利用代码已在野外出现。",
        fix="安装微软 2024 年 3 月补丁日的累积更新（补丁编号 KB5001234），并在边界防火墙封禁来自不可信网络的 445 端口；临时缓解可禁用 SMBv3 压缩功能。",
    ),
    dict(
        cve="CVE-2024-54321", title="Linux Kernel 信息泄露漏洞",
        severity="中危", cvss="5.5", published="2024-05-08", vendor="Linux",
        affected="Linux Kernel 5.10 至 5.15 版本（含长期支持分支）",
        component="内核 netfilter 子系统",
        desc="Linux Kernel 的 netfilter 子系统在释放对象后未正确清理内存，导致信息泄露。本地攻击者可读取内核内存中的敏感信息，例如内核指针、密钥片段与进程数据。",
        exploit="攻击者需先获得本地低权限账号，通过调用特制的 setsockopt 参数组合触发释放后使用，进而读取内核内存中的敏感信息。",
        fix="升级内核到 5.15.152 及以上或 6.1 及以上版本；无法立即升级时可通过关闭非必要的 netfilter 模块降低风险。",
    ),
    dict(
        cve="CVE-2024-10008", title="Apache Struts 2 远程代码执行漏洞",
        severity="中危", cvss="6.8", published="2024-06-20", vendor="Apache",
        affected="Apache Struts 2.0.0 至 2.5.32",
        component="OGNL 表达式解析",
        desc="Apache Struts 2 在处理特定标签的属性时对 OGNL 表达式校验不严，已登录的后台用户可注入表达式执行任意代码。",
        exploit="需要有效的后台账号，登录后在受影响的表单字段中提交恶意 OGNL 表达式。",
        fix="升级到 Struts 2.5.33 及以上版本，并限制后台管理界面的访问来源。",
    ),
    dict(
        cve="CVE-2024-10009", title="OpenSSL 缓冲区溢出拒绝服务漏洞",
        severity="中危", cvss="5.9", published="2024-07-02", vendor="OpenSSL",
        affected="OpenSSL 3.0.0 至 3.0.13",
        component="X.509 证书解析",
        desc="OpenSSL 解析畸形 X.509 证书时会发生缓冲区溢出，导致进程崩溃，造成拒绝服务。",
        exploit="攻击者向服务端提交特制的客户端证书即可触发，无需认证。",
        fix="升级到 OpenSSL 3.0.14 及以上版本，或在 TLS 层关闭客户端证书强制校验。",
    ),
    dict(
        cve="CVE-2024-10010", title="Oracle WebLogic 反序列化远程代码执行漏洞",
        severity="高危", cvss="9.8", published="2024-08-14", vendor="Oracle",
        affected="Oracle WebLogic Server 12.2.1.3、12.2.1.4、14.1.1.0",
        component="T3 协议反序列化",
        desc="WebLogic 的 T3 协议在反序列化对象时未做类型白名单限制，未认证攻击者可通过 T3 端口发送恶意序列化数据执行任意代码。",
        exploit="未认证攻击者向 7001 端口发送特制 T3 请求，利用链成熟，常被勒索团伙批量利用。",
        fix="安装 Oracle 2024 年 7 月关键补丁更新（CPU），或禁用 T3 协议、限制 7001 端口仅内网可访问。",
    ),
    dict(
        cve="CVE-2024-10011", title="MySQL 权限提升漏洞",
        severity="中危", cvss="6.5", published="2024-04-16", vendor="Oracle",
        affected="MySQL 8.0.0 至 8.0.35",
        component="Server: Optimizer",
        desc="MySQL 优化器在处理特定查询时存在权限校验缺陷，拥有建表权限的低权限用户可以提权读取其他库的数据。",
        exploit="攻击者需要已有数据库普通账号，执行特制查询即可绕过权限校验。",
        fix="升级到 MySQL 8.0.36 及以上版本，并收回普通用户不必要的 CREATE 权限。",
    ),
    dict(
        cve="CVE-2024-10012", title="Google Chrome V8 类型混淆远程代码执行漏洞",
        severity="高危", cvss="8.8", published="2024-09-03", vendor="Google",
        affected="Google Chrome 128.0.6613.119 之前的桌面版本",
        component="V8 JavaScript 引擎",
        desc="Chrome 的 V8 引擎存在类型混淆缺陷，攻击者可诱导用户访问恶意网页并在渲染进程执行任意代码。",
        exploit="用户只需使用受影响版本的 Chrome 打开攻击者构造的 HTML 页面即可触发。",
        fix="升级 Chrome 到 128.0.6613.119 及以上版本，重启浏览器使更新生效。",
    ),
    dict(
        cve="CVE-2024-10013", title="Nginx HTTP/2 快速重置拒绝服务漏洞",
        severity="中危", cvss="7.5", published="2024-10-09", vendor="F5",
        affected="nginx 1.25.0 至 1.25.2",
        component="ngx_http_v2_module",
        desc="nginx 的 HTTP/2 模块在客户端快速创建并重置大量流时存在资源耗尽问题，少量连接即可打满服务端 CPU。",
        exploit="单个攻击者用一条 TCP 连接循环发起并重置 HTTP/2 流即可造成拒绝服务。",
        fix="升级到 nginx 1.25.3 及以上版本；临时缓解可设置 keepalive_requests 限制或关闭 HTTP/2。",
    ),
    dict(
        cve="CVE-2024-10014", title="Redis 未授权访问导致远程代码执行漏洞",
        severity="高危", cvss="9.1", published="2024-11-21", vendor="Redis",
        affected="Redis 5.0.0 至 7.2.4（默认配置且未设密码时）",
        component="主从复制与模块加载",
        desc="Redis 默认无密码且监听 0.0.0.0 时，攻击者可利用主从复制写入恶意模块或写计划任务，实现远程代码执行。",
        exploit="攻击者连接 6379 端口，使用 CONFIG SET 修改目录并写入文件，或搭建恶意主节点同步模块。",
        fix="为 Redis 设置强密码、开启 protected-mode、绑定内网地址并禁用 rename-command CONFIG；升级到 7.2.5 及以上版本。",
    ),
    dict(
        cve="CVE-2025-20001", title="协同办公 OA 系统 SQL 注入漏洞",
        severity="中危", cvss="7.2", published="2025-01-15", vendor="某国产 OA 厂商",
        affected="E-cology 9.x 系列（9.00 至 9.56 版本）",
        component="工作流接口 /workflow/request",
        desc="OA 系统工作流接口对用户传入的请求 ID 未做参数化处理，未认证攻击者可注入 SQL 读取数据库中的账号与会话信息。",
        exploit="未认证攻击者构造带 Union 查询的请求参数即可，已有公开 POC。",
        fix="升级到 9.57 版本或联系厂商获取热补丁；在 WAF 上对 /workflow/request 接口做参数白名单。",
    ),
    dict(
        cve="CVE-2025-20002", title="Jenkins 任意文件读取漏洞",
        severity="中危", cvss="7.5", published="2025-02-11", vendor="Jenkins",
        affected="Jenkins LTS 2.426.2 及之前版本",
        component="Stapler 路由",
        desc="Jenkins 的 Stapler 路由在解析路径时对目录穿越过滤不严，拥有 Overall/Read 权限的用户可读取任意文件，包括凭据与密钥。",
        exploit="已登录的普通用户访问含 ../ 的特制 URL 即可读取服务器上的任意文件。",
        fix="升级到 Jenkins 2.426.3 及以上版本，并收紧匿名用户的读取权限。",
    ),
    dict(
        cve="CVE-2025-20003", title="VMware vCenter Server 服务端请求伪造漏洞",
        severity="高危", cvss="8.5", published="2025-03-18", vendor="VMware",
        affected="VMware vCenter Server 7.0 U3 与 8.0 U2 系列",
        component="DCERPC 服务",
        desc="vCenter 的 DCERPC 组件对请求来源缺乏校验，拥有管理员账号的攻击者可构造请求让 vCenter 访问任意内网地址，造成 SSRF 并进一步窃取凭据。",
        exploit="需要已获得 vCenter 管理员权限，通过向 443 端口发送特制请求实现。",
        fix="升级到 vCenter Server 8.0 U2c 及以上版本；限制管理网络访问来源并启用 DCE/RPC 白名单模式。",
    ),
]

RAG_DOCS = {
    "rag_overview": """# RAG 概述：检索增强生成

## 定义
RAG（Retrieval-Augmented Generation，检索增强生成）的核心思想是：先从外部知识库中检索与问题相关的资料，再把检索结果作为上下文一起交给大模型生成答案。RAG 的主要作用是通过检索外部知识注入上下文，让模型回答专有领域问题并减少幻觉，同时让知识更新不必重新训练模型。

## 完整链路
一条完整的 RAG 链路包含：文档解析 → 分块 → Embedding 向量化 → 写入向量库；查询阶段：用户问题 → 查询改写 → 混合检索（BM25 + 向量）→ 元数据过滤 → Rerank 重排序 → 置信度判断（低分拒答）→ LLM 带引用生成 → 评测与 Bad Case 回流。

## 适用场景
企业私有知识问答、客服知识库、安全漏洞情报问答、内部文档助手。知识经常更新、需要给出引用出处、且不允许模型凭空编造的场景，优先选 RAG 而不是微调。

## 常见坑
检索没召回就硬答、分块把关键信息切散、忽略精确编号类查询（如 CVE 编号）。""",
    "chunking": """# 分块策略：chunk_size 怎么定

## 核心结论
分块决定了检索的上限。检索和 Rerank 做得再好，如果关键信息在分块时被切散或切掉，后面都救不回来。

## 常见策略
1. 固定长度切块：每 500 token 切一块并保留 10%~20% 重叠，简单但容易在句子中间断开。
2. 递归字符分割：先按段落、再按句子、最后按字符递归切分，是通用场景的首选。
3. 语义分块：按相邻句子的向量相似度在语义断点处切分，效果最好但需要额外计算。
4. 按文档结构切：按标题、章节切分，保留层级，结构化文档（如漏洞公告、产品手册）首选。

## 参数经验
chunk_size 通常从 300~500 token 起步，overlap 取 10%~20%。但最终必须用评测集验证，哪个数字好就选哪个，而不是靠感觉拍板。

## 父子块（Small-to-Big）
用较小的子块做向量检索以保证命中精度，命中后把子块所属的较大父块（如整节）返回给大模型做生成，兼顾检索精度和上下文完整性。""",
    "hybrid_retrieval": """# 混合检索：BM25 + 向量 + RRF

## 为什么需要混合检索
纯向量检索擅长语义相近的表述，但对精确编号、产品型号、CVE 编号这类字面匹配很弱；BM25 基于词频和逆文档频率打分，擅长精确关键词匹配但对同义改写无能为力。之所以需要在 RAG 中使用混合检索，是因为向量检索对精确编号匹配弱，BM25 补充关键词匹配能力，两者互补。例如查"\"CVE-2024-12345 的补丁编号\"，向量模型可能把别的漏洞公告排到前面，而 BM25 能靠编号把它准确捞回来。

## 怎么融合
常见做法是 RRF（Reciprocal Rank Fusion）：对每路检索结果按排名计算 1/(k + rank) 再求和，k 常取 60。RRF 用排名而非原始分数融合，避免了向量余弦相似度和 BM25 分数量纲不同的问题。

## 检索阶段的分工
召回阶段求全不求准：向量召回到语义相关候选，BM25 召回到精确匹配候选，两路各取 top 20~50 合并去重，交给 Rerank 精排。""",
    "rerank": """# Rerank：精排为什么必须有

## 解决什么问题
召回（向量或 BM25）是为速度和覆盖率优化的，top-1 不总是正确答案。Rerank 在 RAG 链路里解决的是召回阶段求全不求准的问题：用更强的交叉编码器对候选重新逐一打分排序，提升最终送进大模型的上下文精度。

## 工程做法
第一阶段检索召回 top_k = 20~50 个候选块，第二阶段用 bge-reranker 之类的重排模型对每个（问题，候选）对打分，取 top_n = 3~5 送入生成。重排模型计算量比向量检索大，所以只对少量候选做。

## 效果与代价
不加重排时，向量相似度高的噪声块会挤进上下文，模型"检索看起来对但答案错"。加了 Rerank 后 context_precision 通常明显上升，代价是每次查询多几十到几百毫秒的延迟。""",
    "eval_metrics": """# RAG 评测指标：RAGAS 四件套

## 指标含义
1. faithfulness（忠实度）：答案中的每个论断是否都能在检索到的上下文里找到依据，衡量幻觉程度。
2. answer_relevancy（答案相关性）：答案是否切题回答用户问题。
3. context_precision（上下文精确率）：送入上下文的块里有多少是真正相关的，衡量检索精度。
4. context_recall（上下文召回率）：ground_truth 里的关键信息有多少被检索到的上下文覆盖。

## 评测集怎么建
每条样本包含 question（问题）、ground_truth（参考答案）、relevant_source（正确来源文档）。通常 50 条起步，覆盖精确查询（含 CVE 编号）、语义查询、多跳问题、以及知识库里没有答案应当拒答的问题。

## 怎么用
优化前后各跑一遍，对比四个指标和整体趋势；把答错、检索错的样本归入 Bad Case 分类，逐类修复后复测，形成闭环。""",
    "hallucination": """# 幻觉治理与拒答

## 幻觉的来源
大模型在没有依据时会"顺口编造"，尤其是知识库里没有答案的问题、以及精确编号类细节。RAG 把幻觉从"凭空发挥"变成"检索错了或没检索到就硬答"。

## 治理手段
降低 RAG 系统幻觉的常用手段包括：混合检索、Rerank、引用溯源、置信度阈值拒答、评测集持续验证。具体做法是：在 prompt 里要求只依据给定资料回答，为每条事实标出引用块编号；对检索 top 分数低于阈值的问题直接拒答，明确回复"知识库中没有相关信息"；对诱导性问题（如库里不存在的编号）在评测集里专门列出回归测试。

## 拒答是能力不是缺陷
用户问的问题库里没有时，硬答就是幻觉。置信度阈值 + 明确说"不知道"能显著提升可信度，并在答案中说明缺少哪方面资料。""",
    "rag_vs_finetune": """# RAG 与微调怎么选

## RAG 的特点
知识放在外部向量库里，检索后注入上下文。优点：知识更新只需重建索引，答案可以给出引用出处，成本低、可解释。适合知识频繁更新、有大量私有文档、需要引用溯源的场景。

## 微调的特点
用业务数据继续训练模型权重，改变的是模型的行为和风格。优点：能固定输出格式、对齐领域语气与流程规范，推理时不需要额外检索。缺点：知识固化在权重里，更新需要重新训练，成本高，难以给出出处。

## 结论
RAG 适合知识频繁更新、需要引用溯源的场景；微调适合固定格式和行为对齐。两者不互斥：常见组合是先微调让模型学会领域术语和输出格式，再用 RAG 注入实时知识。""",
    "prompt_versioning": """# Prompt 版本管理

## 为什么
prompt 是配置而不是代码字符串，需要能 diff、能 review、能回滚、能灰度、能追溯到"这条回答是哪版 prompt 产生的"。

## 做法
按 prompts/<name>/vN.md 一版一文件管理，文件由 front matter（id、version、changelog、声明变量）和 {{变量}} 正文组成。加载器负责：版本按数字排序取 latest、元数据与文件名自洽校验、变量双向校验 fail fast、版本解析优先级为显式传参高于环境变量钉版高于 latest；渲染时返回 version 与正文 sha，写入调用日志。

## 灰度与回滚
环境变量 PROMPT_VERSION_<ID> 可以把线上钉在某个版本，回滚只需改环境变量重启，不改代码不发版。正文改动但版本号未改会导致 sha 漂移，CI 中校验"正文变更必须同时升 version"。

## 改完要验证
改动 prompt 必须过评测集：固定输入 + 断言（格式、必含字段、拒答边界），跑分对比后再上线。""",
}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for old in OUT.glob("*.md"):
        old.unlink()

    n = 0
    for v in VULNS:
        body = f"""# {v['cve']} {v['title']}

> 样例数据：用于 RAG 示例实验（合成数据），非官方公告。

## 基本信息
- 漏洞编号：{v['cve']}
- 发布时间：{v['published']}
- 厂商：{v['vendor']}
- 受影响组件：{v['component']}

## 影响范围
{v['affected']}

## 危害等级
CNNVD 等级：{v['severity']}
CVSS 3.1 评分：{v['cvss']}

## 漏洞描述与利用方式
{v['desc']}
{v['exploit']}

## 修复方案
{v['fix']}
"""
        (OUT / f"vuln_{v['cve']}.md").write_text(body, encoding="utf-8")
        n += 1

    for name, text in RAG_DOCS.items():
        (OUT / f"rag_{name}.md").write_text(text + "\n", encoding="utf-8")
        n += 1

    print(f"written {n} docs to {OUT}")


if __name__ == "__main__":
    main()
