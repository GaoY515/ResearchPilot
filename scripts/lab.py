"""不依赖模型服务的实验入口。"""
import argparse
import json

from researchpilot.lab import history, run_experiment


def main():
    p = argparse.ArgumentParser(description="小型时序预测实验")
    p.add_argument("action", choices=["run", "history"])
    p.add_argument("--lr", type=float)
    p.add_argument("--hidden", type=int)
    p.add_argument("--timeout", type=int, default=600)
    p.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    p.add_argument("--template", action="store_true", help="使用 experiments/time_series 中的本地代码")
    args = p.parse_args()
    if args.action == "history":
        result = history()
    else:
        result = run_experiment(args.lr, args.hidden, args.device, args.timeout, args.template)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if args.action == "run" and result["status"] not in ("kept", "reverted"):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
