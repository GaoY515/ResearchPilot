"""阶段 1 · 第 4 步：结构化输出。

场景（后面"分析员"会用到）：训练日志是给人看的一堆杂乱文字，
程序没法直接拿来做判断。让模型把它读成固定格式的数据，
程序就能用 if result.improved: 来决定保留还是回退。

运行：.venv\\Scripts\\python scripts\\demo_structured.py
"""
from pydantic import BaseModel, Field

from researchpilot.llm import LLMClient


# 用 Pydantic 定义"我们想要的数据长什么样"。
# Field 里的 description 会被写进 Schema 发给模型，相当于字段说明书。
#
# 两个设计教训（第一版踩过的坑）：
# 1. 报错时根本没有指标，但字段写成 float 必填，模型就会编一个 0.0 塞进去。
#    → 可能不存在的值要允许为 None（float | None）。
# 2. "是否提升"是一道减法题，不该让模型判断。模型只负责"读"，"算"交给代码。
#    → improved 从模型输出里删掉，改成下面用代码计算的属性。
class ExperimentResult(BaseModel):
    metric_name: str = Field(description="主要评估指标名称，如 MAE、RMSE、Accuracy")
    baseline: float = Field(description="基线模型在该指标上的数值")
    new_value: float | None = Field(description="本次实验在该指标上的数值；训练报错没有结果时为 null")
    lower_is_better: bool = Field(description="该指标是否越小越好")
    crashed: bool = Field(description="训练过程是否报错中断")
    note: str = Field(description="一句话总结本次实验")

    @property
    def improved(self) -> bool:
        if self.crashed or self.new_value is None:
            return False
        if self.lower_is_better:
            return self.new_value < self.baseline
        return self.new_value > self.baseline


LOG_OK = """
[2026-12-13 22:41:07] epoch 48/50  train_loss=0.2213  val_MAE=19.62
[2026-12-13 22:41:31] epoch 49/50  train_loss=0.2198  val_MAE=19.55
[2026-12-13 22:41:55] epoch 50/50  train_loss=0.2190  val_MAE=19.51
best checkpoint saved. test MAE: 19.47 | test RMSE: 31.20
(baseline reference: MAE 19.80, RMSE 31.95)  wavelet=learnable  lr=1e-3
"""

LOG_CRASH = """
[2026-12-13 23:05:12] epoch 1/50  train_loss=1.8821
Traceback (most recent call last):
  File "train.py", line 88, in forward
    x = self.attn(x) + self.pos_emb
RuntimeError: The size of tensor a (207) must match the size of tensor b (228) at non-singleton dimension 1
(baseline reference: MAE 19.80)
"""

client = LLMClient()
for name, log in [("正常日志", LOG_OK), ("报错日志", LOG_CRASH)]:
    result = client.chat_json(
        [{"role": "user", "content": f"解析这段训练日志，以 test MAE 为准：\n{log}"}],
        schema=ExperimentResult,
    )
    print(f"\n=== {name} ===")
    print(result.model_dump_json(indent=2))
    # 拿到的是一个真正的 Python 对象，程序可以直接做判断
    action = "保留 ✅" if result.improved and not result.crashed else "回退 ❌"
    print(f"→ 程序决策：{action}")

print(f"\n{client.usage.summary()}")
