"""固定演示任务。只读取同目录中的配置，不接收用户命令。"""
import json
from pathlib import Path
import sys

import torch

from evaluate import dataset, evaluate
from model import Forecaster


def main():
    cfg = json.loads(Path("config.json").read_text(encoding="utf-8"))
    requested = sys.argv[1]
    torch.set_num_threads(2)
    torch.manual_seed(cfg["seed"])
    device = "cpu"
    free_mb = None
    if requested != "cpu" and torch.cuda.is_available():
        free_mb = torch.cuda.mem_get_info()[0] // 2**20
        if free_mb >= 1024:
            device = "cuda"
    if requested == "cuda" and device != "cuda":
        raise RuntimeError("CUDA unavailable or less than 1024 MiB free")
    print("device", device, "free_MiB", free_mb, flush=True)
    train, val, std = dataset()
    train, val = train.to(device), val.to(device)
    model = Forecaster(cfg["hidden"]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    for epoch in range(cfg["epochs"]):
        model.train()
        for batch in train.split(64):
            optimizer.zero_grad()
            pred = model(batch[:, :-1, None].contiguous())
            loss = torch.nn.functional.mse_loss(pred, batch[:, -1])
            loss.backward()
            optimizer.step()
        print(epoch + 1, "loss", float(loss.detach()), flush=True)
    scores = evaluate(model, val, std)
    torch.save(model.state_dict(), "weights.pt")
    result = dict(**scores, device=device, free_mb=free_mb, torch_version=str(torch.__version__),
                  gpu=torch.cuda.get_device_name() if device == "cuda" else None)
    Path("result.json").write_text(json.dumps(result, allow_nan=False), encoding="utf-8")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
