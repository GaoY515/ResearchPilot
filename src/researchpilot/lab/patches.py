"""只允许对内置 Forecaster 的三个位置做精确的整行替换。"""
from difflib import unified_diff

from pydantic import BaseModel, ConfigDict, Field

LAYERS = tuple(
    f"self.lstm = nn.{cell}(1, hidden{depth}, batch_first=True)"
    for cell in ("LSTM", "GRU", "RNN") for depth in ("", ", num_layers=2")
)
HEADS = (
    "self.head = nn.Linear(hidden, 1)",
    "self.head = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, 1))",
    "self.head = nn.Sequential(nn.Dropout(0.2), nn.Linear(hidden, 1))",
    "self.head = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))",
)
READOUTS = tuple(
    f"return self.head({expr}).squeeze(-1)"
    for expr in ("sequence[:, -1]", "sequence.mean(dim=1)", "sequence.max(dim=1).values")
)
GROUPS = (LAYERS, HEADS, READOUTS)


class Edit(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    old: str = Field(min_length=1, max_length=200)
    new: str = Field(min_length=1, max_length=200)


class Patch(BaseModel):
    model_config = ConfigDict(extra="forbid")
    edits: list[Edit] = Field(max_length=3)


def apply(source, patch):
    if not patch.edits:
        raise ValueError("没有可执行的修改")
    lines = source.splitlines()
    touched = set()
    for edit in patch.edits:
        old, new = edit.old.strip(), edit.new.strip()
        group = next((i for i, choices in enumerate(GROUPS) if old in choices and new in choices), None)
        if group is None or group in touched or old == new:
            raise ValueError("只能在同一组选项内修改一次，且必须有实际变化")
        touched.add(group)
        target = "        " + old
        if lines.count(target) != 1:
            raise ValueError("原始行必须恰好匹配一次，请重新核对基线")
        lines[lines.index(target)] = "        " + new
    updated = "\n".join(lines) + "\n"
    compile(updated, "model.py", "exec")
    return updated


def preview(source, patch):
    return "".join(unified_diff(source.splitlines(True), apply(source, patch).splitlines(True),
                                fromfile="best/model.py", tofile="candidate/model.py", n=1))
