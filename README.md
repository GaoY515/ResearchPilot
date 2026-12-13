# ResearchPilot

一个能自主做科研实验的 Agent：给它一个研究任务和一份基线代码，它会自己查论文找改进思路、修改代码、跑实验、根据真实指标决定保留还是回退，最后输出一份每个结论都有实验证据的研究报告。

> 你睡觉的时候，它在你的 GPU 上替你做实验。

> 🚧 开发中，按阶段逐步构建。

## 为什么不直接用 ChatGPT / Claude？

聊天式 AI 能帮你想点子、写代码，但做不到：
- 在你的机器上**真正训练模型**、拿到真实指标
- **无人值守**地连续做几十次"改代码 → 跑 → 看结果"
- 记住你**跑过哪些失败的实验**
- 保证结论是**真跑出来的**，而不是猜的

## 架构

```
研究任务 + 基线代码
        │
  ① 文献调研员   搜论文、读论文，提出带出处的改进假设
        │
  ② 实验员 ◀──┐  选假设 → 改代码 → 修报错
        │     │
  ⑤ 实验室管理员 │  隔离运行训练、控制时间预算、记录实验（非 AI）
        │     │
  ③ 分析员 ───┘  变好保留，变差回退，决定下一步
        │
  ④ 报告撰写员   写报告，每个结论附实验证据
```

## 进度

- [x] 阶段 0：项目初始化
- [x] 阶段 1：大模型对话与结构化输出
- [x] 阶段 2：[工具调用及验证步骤](docs/learning/02-function-calling.md)（搜论文 / 读写练习文件 / 受限命令）
- [x] 阶段 3：[手写 ReAct Agent 循环与修错演示](docs/learning/03-react.md)
- [x] 阶段 4：[文献调研员、分项目知识库与切块评测](docs/learning/04-literature-rag.md)
- [x] 阶段 5：[实验执行器、版本回退与训练配置](docs/learning/05-experiment-runner.md)
- [x] 阶段 6：[受限代码修改、修错与五组对照](docs/learning/06-coding-agent.md)
- [x] 阶段 7：[多源检索、引文追踪与项目阅读清单](docs/learning/07-discovery.md)
- [ ] 阶段 8：问题发现与诊断实验
- [ ] 阶段 9：实验记忆与防作弊
- [ ] 阶段 10：创新评审
- [ ] 阶段 11：自主实验循环
- [ ] 阶段 12：LangGraph 多 Agent 编排
- [ ] 阶段 13：科研记忆
- [ ] 阶段 14：真实任务与评测隔离
- [ ] 阶段 15：界面与服务器
- [ ] 阶段 16：评测、Docker 与 CI

## 快速开始

```bash
pip install -r requirements.txt && pip install -e .
cp .env.example .env          # 然后填入你的 API Key
python scripts/check_llm.py   # 测试 API 是否连通
python scripts/chat.py        # 默认 ReAct 多步模式，输入 /tools 切换单轮工具模式，输入 /plain 切换流式聊天
python -m pytest -q           # 运行测试
```
