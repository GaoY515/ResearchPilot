"""固定协议：过去 24 点预测下一点。只返回验证集指标。"""
import torch


def dataset():
    t = torch.arange(1200, dtype=torch.float32)
    noise = torch.randn(len(t), generator=torch.Generator().manual_seed(2026))
    series = 100 + 25 * torch.sin(t * (2 * torch.pi / 24)) + 9 * torch.cos(
        t * (2 * torch.pi / 168)) + 2 * noise
    mean, std = series[:800].mean(), series[:800].std()
    windows = ((series - mean) / std).unfold(0, 25, 1)
    # 目标时间 24..799 用于训练，800..999 用于验证，1000..1199 保留。
    train, val = windows[:776], windows[776:976]
    return train, val, std


@torch.no_grad()
def evaluate(model, val, std):
    model.eval()
    pred = model(val[:, :-1, None].contiguous())
    error = (pred - val[:, -1]) * std.item()
    return {"val_mae": error.abs().mean().item(), "val_rmse": error.square().mean().sqrt().item()}
