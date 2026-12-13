# PaperPilot

一个能自己检索、阅读论文，并生成带真实引用的综述报告的科研助手 Agent。

> 🚧 开发中，按阶段逐步构建。

## 进度

- [x] 阶段 0：项目初始化
- [ ] 阶段 1：大模型对话与结构化输出
- [ ] 阶段 2：工具调用（Function Calling）
- [ ] 阶段 3：手写 ReAct Agent
- [ ] 阶段 4：RAG 论文知识库
- [ ] 阶段 5：混合检索与检索评测
- [ ] 阶段 6：迁移到 LangGraph
- [ ] 阶段 7：多 Agent 综述生成
- [ ] 阶段 8：长期记忆与 MCP
- [ ] 阶段 9：FastAPI + Streamlit
- [ ] 阶段 10：评测与可观测性
- [ ] 阶段 11：Docker 与 CI

## 快速开始

```bash
pip install -r requirements.txt
cp .env.example .env   # 然后填入你的 API Key
python scripts/check_llm.py   # 测试 API 是否连通
```
