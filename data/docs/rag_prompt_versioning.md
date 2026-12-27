# Prompt 版本管理

## 为什么
prompt 是配置而不是代码字符串，需要能 diff、能 review、能回滚、能灰度、能追溯到"这条回答是哪版 prompt 产生的"。

## 做法
按 prompts/<name>/vN.md 一版一文件管理，文件由 front matter（id、version、changelog、声明变量）和 {{变量}} 正文组成。加载器负责：版本按数字排序取 latest、元数据与文件名自洽校验、变量双向校验 fail fast、版本解析优先级为显式传参高于环境变量钉版高于 latest；渲染时返回 version 与正文 sha，写入调用日志。

## 灰度与回滚
环境变量 PROMPT_VERSION_<ID> 可以把线上钉在某个版本，回滚只需改环境变量重启，不改代码不发版。正文改动但版本号未改会导致 sha 漂移，CI 中校验"正文变更必须同时升 version"。

## 改完要验证
改动 prompt 必须过评测集：固定输入 + 断言（格式、必含字段、拒答边界），跑分对比后再上线。
