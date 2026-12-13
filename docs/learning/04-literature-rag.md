# 阶段 4｜给 ResearchPilot 建一个论文知识库

## 先体验，再看代码

从仓库根目录启动。新电脑先用 Python 3.12 虚拟环境安装项目与依赖，配置 .env。第一次检索会下载约 83 MB 的 all-MiniLM-L6-v2，后续在 CPU 上计算向量。生成假设会把选中的论文片段发给你配置的模型。

```powershell
.\.venv\Scripts\python.exe scripts\chat.py
```

每行是一条独立输入。已跑过演示的电脑可以跳过两条 /index。

```text
/project 交通预测示例
/index 2301.06650v3
/index 2410.19192v3
/library
从当前知识库找一段关于动态回归的证据，给出页码。
/research traffic forecasting dynamic regression topology evolution | 怎样改进交通预测模型？
/archive 2410.19192v3
/library
/restore 2410.19192v3
```

- /project 只指定当前进程的活动项目。重启后默认是 default。切换项目或归档时清空对话，避免把前一个项目的聊天历史带进来。
- /archive 暂停检索，保留原 PDF 和向量，不释放磁盘。相同 ID 在不同项目可分别归档。同一个版本号重复入库会跳过，建议始终用带版本的 ID。
- /research 左侧用英文检索，右侧写中文目标。内置编码器以英文为主。一般聊天可用中文，ReAct 会按提示生成英文查询。
- 也可以直接说“搜索一篇交通流预测论文，选择最相关的一篇入库，再查找它的方法并标注 PDF 页码”。观察 search_arxiv → index_paper → search_library。直接对话的自由回答需自行核对；/research 会额外执行逐字引文校验。

## 面试讲法

我把搜索和全文入库分开。搜索先拿标题和摘要，精读时才下载公开 arXiv PDF。用 pypdf 按页提取文字，每页独立切块，保存原文、论文编号和页码。长块拆成 96 词的小段，使用 MiniLM 编码后取均值并归一化，再写入当前项目的持久化 Chroma 集合。提问时用相同编码器检索活动片段，模型基于检索证据生成待验证的假设。

/research 检索前 8 个相关片段。模型提供证据序号、原句、假设、预期效果和验证方案。程序核对序号与连续原文，从数据库填入页码和链接。未满 5 条时最多补一次，仍不足就如实返回。原句匹配只能证明出处，不能证明假设有效。实验验证留给后续阶段。

## 为什么选 512 词

两篇公开论文 [动态回归](https://arxiv.org/abs/2301.06650v3) 和 [TEAM](https://arxiv.org/abs/2410.19192v3) 共 48 页。固定编码器、余弦相似度和 1/8 重叠，10 道问题预先指定证据页。将同一篇的同页片段合并排名，记录首位和前三个不同页面是否出现指定页。

|块大小（英文空格词数）|片段数|首位命中|前三命中|
|---|---:|---:|---:|
|256|139|2/10|6/10|
|512|76|2/10|6/10|
|1024|56|3/10|4/10|

512 与 256 的前三命中相同，少存 63 个片段，因此保留 512 作为当前默认值。页末实际长度可能更短。样本小且部分题含表号，不能推断该值对所有领域最优。当前只做向量检索，专有词和表格仍会漏检，下一步可对照 BM25 和重排。

## 文件与复现

- src/researchpilot/literature/library.py 负责 PDF、切块与 Chroma。data/papers、data/parsed、data/chroma_db 在本机，Git 忽略整个 data/。只接受现代数字 arXiv ID，限制 25 MB 和 100 页，不含 OCR。
- src/researchpilot/tools/literature_tools.py 把入库、查询、列表注册到 ReAct。research.py 负责结构化生成和核验，cli.py 负责用户指令。
- scripts/demo_literature.py 使用两篇固定论文复现实验，更新 data/reports/traffic-demo.json。模型只提出研究方案，不会真实训练。
- scripts/eval_chunks.py 重跑切块实验，逐题名次保存在 data/chunk-eval.json。首次运行需联网下载资料，评测不用付费 LLM。
- python -m pytest -q 运行离线测试。
