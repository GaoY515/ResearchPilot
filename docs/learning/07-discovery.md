# 阶段 7｜多源文献调研

## 从聊天入口试一下

在项目根目录启动 .venv 下的 Python，运行 scripts/chat.py。普通对话可以说“帮我找 SurfFold 论文，给出 DOI 和数据来源”。看终端中的 search_papers 调用，检查模型是否只用原名。需要指定流程时按行输入：

    /project 交通预测
    /find traffic forecasting
    /save 1
    /survey 交通流预测中如何应对道路拓扑变化
    /reading
    /refs 10.1142/s2196888822500324
    /cited 10.1142/s2196888822500324

- /find 直接搜英文关键词或模型名，不调用大模型。/survey 把中文主题拆成英文主查询和一条可选扩展，最多显示 8 条题录。摘要足够时给出方法、原句和待验证的问题。外部 API 只接收查询词或 DOI，调研时配置的模型会收到主题和候选摘要。
- /refs 查该文引用了谁。/cited 查后来谁引用了该文。有些引文源只有 DOI，不提供题名。
- /save 1 2 仅收藏当前项目最近一次斜杠查询结果的编号。普通对话不写入收藏。/reading 查看项目清单，题录和已核对的摘要笔记保存在 data/surveys 下。模型可用 search_reading_list 查询前五项。收藏不等于全文入库。
- 有 arXiv 编号时，用 /index 编号 进入阶段 4 的 PDF 全文知识库，再用 /research 检索。期刊 DOI 暂不自动下载全文。
- 连接 API 的过程中可能限流或超时。可在本地 .env 配置可选的 OPENALEX_API_KEY 和 SEMANTIC_SCHOLAR_API_KEY，切勿提交密钥。用量和额度以各服务为准。

## 数据怎么走

1. 正常对话走 ReAct → search_papers。专题命令走 survey.py → discover。找专名先查原词，专题允许扩展。查询失败可以换词。
2. sources.py 负责 arXiv、Crossref、OpenAlex、Semantic Scholar、Europe PMC 的请求和解析，统一为标题、年份、DOI、摘要、链接、arXiv 编号和来源。引文追踪另接入 OpenCitations。
3. discovery.py 用最多 5 个线程并发，每个来源一次最多请求 5 条。独立记录成功数、错误和限流。0 代表接口返回空，429 代表被限流。根据 DOI、去掉版本号的 arXiv ID、规范化标题合并，保留出处。不同正式 DOI 不依靠同标题强行合并。
4. 按标题、摘要关键词覆盖率和短语命中排序。混合来源的年份含义不同，最新只在有限候选中按年份排序，不能保证全球最新或全面召回。精确首次提交时间用单独的 arXiv 工具。
5. /survey 通过 Pydantic 约束论文序号及字段，并在程序内验证引文确实存在于对应摘要。没有摘要就不写方法结论。模型提出的研究空白仍然需要全文和数据验证。

## 可复述的失败案例

最初只查 arXiv，搜模型名称时还会额外加上猜测的关键词。换成多源检索后，仅用 SurfFold 就通过 Crossref 命中 DOI 10.1093/bioinformatics/btaf666。那一轮 OpenAlex 和 Semantic Scholar 限流，Europe PMC 连接失败。聚合层保留了有效命中，也如实说明检索盲区。一次成功不能推算整体召回率。

## 面试自测

- 为什么不直接让模型列论文？真实元数据可用于核对 DOI、来源与引文，模型只参与生成查询和整理证据。
- 并发和多 Agent 有什么区别？并发的是多个 HTTP 请求，仍由同一个研究助手调用工具。
- 怎么评估？准备覆盖多个领域的已知 DOI 清单，用相同查询对比单源与多源的前五命中率、重复率、耗时和失败率。这个大样本对照还未执行。
