# 阶段 5｜怎样把一次训练交给程序管理

## 先体验

打开项目根目录，在 PowerShell 里逐行执行。前两条不需要模型 API。

```powershell
.\.venv\Scripts\python.exe scripts/lab.py history
.\.venv\Scripts\python.exe scripts/lab.py run --lr 0.008 --device auto
.\.venv\Scripts\python.exe scripts/chat.py
```

聊天中输入“把学习率设为 0.008，训练一次 LSTM”。检查参数，输入 yes 才启动。再问“查最近五次实际训练，哪个验证 MAE 最低？”用 experiment_history 查 SQLite，区别于阶段 2 的模拟 EXP001。聊天模式会把工具返回的训练记录发给模型。历史按此演示任务共享，与论文项目无关。

主项目需要 Python 3.11+ 和 Git。新机器可在安装 requirements.txt 后安装项目 pip install -e ".[train]"。若已有单独的 PyTorch 环境，可在当前终端设置 $env:RESEARCHPILOT_TRAIN_PYTHON 指向其 python.exe，或在 data/lab/python.txt 单行写入路径。优先级为环境变量、本地文件、主解释器。本次演示使用单独的 PyTorch 2.4.1 环境。auto 在 CUDA 不可用或可用显存低于 1024 MiB 时用 CPU。显存预检不能完全避免 OOM。

## 一次请求经过哪里

1. scripts/chat.py → ReActAgent → run_lstm。模型只提出学习率、隐藏维度和设备。程序校验参数，要求人工确认。默认 ReAct 模式每个任务最多请求一次训练。
2. lab/runner.py 获取文件锁，取 best 对应的代码与配置，在独立目录生成候选快照并记录 Git 提交。首次从 experiments/time_series 读取。
3. 子进程用固定入口训练。标准输出和错误进入 train.log，最多 600 秒。超时终止直接子进程。此模板不启动额外工作进程，目录隔离也不是安全沙箱，不能运行不可信代码。
4. evaluate.py 在验证集计算 MAE、RMSE。主程序读取 result.json，检查字段、指标是否有限、快照是否被改动。SQLite 记录耗时、配置、提交号、父版本和状态。模型不用猜日志里的数字。
5. 验证 MAE 严格降低时移动 best 引用，否则保持原版。后续从 best 重新训练，不续训权重。kept 表示当时刷新纪录，最近一次 kept 才是当前最佳。失败、超时及被淘汰的候选仍可查。项目源码与实验仓库分离。

## 实测记录

固定生成 1200 点模拟时序，用过去 24 点预测下一点。标准化参数仅来自前 800 点，验证目标时间为 800–999，最后 200 点不参与调参。固定种子 42，训练 8 轮，RTX 4060 Laptop GPU。指标为验证 MAE，越小越好。

|运行|学习率|隐藏维度|MAE|处理|
|---|---:|---:|---:|---|
|基线|0.01|16|2.1077|保留|
|降低学习率|0.0001|16|15.0695|回退|
|增加隐藏维度|0.01|32|2.0901|保留|
|重新调整学习率|0.005|32|2.1456|回退|
|故意限制为 1 秒|0.01|32|无|超时，最佳版本不变|

这是单种子功能验收。没有验证统计显著性，也不能当作真实交通数据集上的效果。正式自动筛选还需多种子复测和最小提升阈值。

## 自己改一行做验收

在 experiments/time_series/model.py 中调整自己信任的模型代码，再运行以下命令。--template 读取整个本地模板，包括 config.json。对比时注意固定其他参数。只有 CLI 能主动选择本地模板，聊天工具不接受路径或脚本。不要修改训练或评测协议再与旧基线比较。

```powershell
.\.venv\Scripts\python.exe scripts/lab.py run --template --hidden 32 --lr 0.01
git --git-dir=data/lab/versions.git show best:config.json
git --git-dir=data/lab/versions.git log --all --oneline --graph
```

在 data/lab/runs/运行编号 下查看源文件、train.log、result.json、weights.pt。失败时可能没有结果和权重。记录在 data/lab/history.sqlite3，实验 Git 仓库在 data/lab/versions.git，均不上传。各轮文件会占用本地磁盘。

## 面试回答

我把模型决策和实验执行拆开。模型发起训练请求，执行器负责参数校验、资源检查、子进程超时和结果解析。我在独立 Git 仓库为候选建快照，SQLite 关联代码版本与指标。用一次故意超时和两组退化配置验证，失败记录可查，下一轮依然从最佳版本开始。

追问“能否通宵自主改模型？”当前支持固定任务的受限调参和版本管理。自动修改模型与连续决策分别是阶段 6 和 7。
