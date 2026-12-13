"""固定模板 → 独立快照 → 有界训练 → 校验 → 晋升或维持上一版本。"""
import hashlib
import json
import os
import sqlite3
import subprocess
import sys
import time
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from filelock import FileLock, Timeout
from pydantic import BaseModel, ConfigDict, Field

ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / "experiments" / "time_series"
LAB = ROOT / "data" / "lab"
FILES = ("train.py", "evaluate.py", "model.py", "config.json")


class Config(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    lr: float = Field(ge=0.00001, le=0.1)
    hidden: int = Field(ge=2, le=128)
    epochs: int = Field(ge=1, le=50)
    seed: int = Field(ge=0, le=2147483647)


class Result(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    val_mae: float = Field(ge=0)
    val_rmse: float = Field(ge=0)
    device: Literal["cpu", "cuda"]
    free_mb: int | None
    gpu: str | None
    torch_version: str


@contextmanager
def db():
    LAB.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(LAB / "history.sqlite3")
    conn.row_factory = sqlite3.Row
    try:
        with conn:
            conn.execute("""CREATE TABLE IF NOT EXISTS runs (
                id TEXT PRIMARY KEY, started TEXT, status TEXT, config TEXT, protocol TEXT,
                revision TEXT, parent TEXT, seconds REAL, val_mae REAL, val_rmse REAL,
                device TEXT, error TEXT)""")
            yield conn
    finally:
        conn.close()


def history(limit=10):
    with db() as conn:
        rows = conn.execute("SELECT * FROM runs ORDER BY rowid DESC LIMIT ?", (limit,))
        return [dict(row) | {"config": json.loads(row["config"])} for row in rows]


def git(*args, cwd=None):
    # 独立仓库，避免继承主仓库的索引或引用。
    repo = LAB / "versions.git"
    if not repo.exists():
        subprocess.run(["git", "init", "--bare", str(repo)], capture_output=True,
                       timeout=15, check=True)
    command = ["git", "--git-dir", str(repo), "-c", "core.autocrlf=false",
               "-c", "user.name=ResearchPilot", "-c", "user.email=lab@localhost"]
    if cwd:
        command.extend(["--work-tree", str(cwd)])
    return subprocess.run([*command, *args], cwd=cwd, capture_output=True,
                          text=True, encoding="utf-8", check=True, timeout=15,
                          env={k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
                          ).stdout.strip()


def snapshot(folder, run_id, parent):
    git("read-tree", "--empty")
    git("add", "--", *FILES, cwd=folder)
    tree = git("write-tree")
    revision = git("commit-tree", tree, *(["-p", parent] if parent else []), "-m", run_id)
    git("update-ref", "refs/runs/" + run_id, revision)
    return revision


def keep(revision):
    git("update-ref", "refs/heads/best", revision)


def revert(parent):
    # 候选从未写入 best；显式恢复引用，失败记录与源码仍可追溯。
    if parent:
        keep(parent)
    else:
        git("update-ref", "-d", "refs/heads/best")


def interpreter():
    setting = LAB / "python.txt"
    if os.environ.get("RESEARCHPILOT_TRAIN_PYTHON"):
        return os.environ["RESEARCHPILOT_TRAIN_PYTHON"]
    if setting.exists():
        return setting.read_text(encoding="utf-8-sig").strip()
    return sys.executable


def train(folder, device, timeout):
    allowed = {"SYSTEMROOT", "WINDIR", "TEMP", "TMP", "PATH", "HOME", "USERPROFILE",
               "LOCALAPPDATA", "APPDATA", "CUDA_VISIBLE_DEVICES", "CUDA_PATH"}
    env = {k: v for k, v in os.environ.items() if k.upper() in allowed}
    env["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    bootstrap = "import sys,runpy;sys.path.insert(0,'.');runpy.run_path('train.py',run_name='__main__')"
    with (folder / "train.log").open("wb") as log:
        proc = subprocess.run([interpreter(), "-I", "-u", "-c", bootstrap, device],
                              cwd=folder, env=env, stdin=subprocess.DEVNULL, stdout=log,
                              stderr=subprocess.STDOUT, timeout=timeout, shell=False)
    if proc.returncode:
        raise RuntimeError(f"训练退出码 {proc.returncode}，请查看 train.log")
    return Result.model_validate_json((folder / "result.json").read_bytes())


def run_experiment(lr=None, hidden=None, device="auto", timeout=600, use_template=False, *, patch=None, expected_base=None, compare_only=False):
    if device not in ("cpu", "cuda", "auto") or not 0 < timeout <= 600:
        raise ValueError("请检查设备或超时（最多 600 秒）")
    LAB.mkdir(parents=True, exist_ok=True)
    try:
        with FileLock(str(LAB / "runner.lock"), timeout=0):
            return _run(lr, hidden, device, timeout, use_template, patch, expected_base, compare_only)
    except Timeout:
        raise ValueError("已有训练在运行，请稍后重试") from None


def _run(lr, hidden, device, timeout, use_template, patch, expected_base, compare_only):
    with db() as conn:
        conn.execute("UPDATE runs SET status='interrupted' WHERE status='running'")
        best = conn.execute("SELECT * FROM runs WHERE status='kept' ORDER BY rowid DESC LIMIT 1").fetchone()
    parent = best["revision"] if best else None
    ref = git("for-each-ref", "--format=%(objectname)", "refs/heads/best")
    if ref != (parent or ""):
        revert(parent)
    files = {}
    for name in FILES:
        if parent and not use_template:
            files[name] = git("show", f"{parent}:{name}") + "\n"
        else:
            files[name] = (SOURCE / name).read_text(encoding="utf-8-sig").strip() + "\n"
    if patch is not None:
        from .patches import apply
        if not parent or expected_base != parent:
            raise ValueError("基线已变化，请重新生成补丁")
        if use_template or lr is not None or hidden is not None:
            raise ValueError("结构对照实验不允许修改其他参数")
        files["model.py"] = apply(files["model.py"], patch)
    cfg = json.loads(files["config.json"])
    cfg.update({k: v for k, v in {"lr": lr, "hidden": hidden}.items() if v is not None})
    config = Config.model_validate(cfg).model_dump_json()
    files["config.json"] = config + "\n"
    protocol = hashlib.sha256(json.dumps([files["train.py"], files["evaluate.py"],
                                          cfg["seed"], cfg["epochs"]]).encode()).hexdigest()
    if best and best["protocol"] != protocol:
        raise ValueError("训练/评测协议、种子或轮数发生变化，拒绝与原基线比较")
    run_id = "run_" + uuid.uuid4().hex[:12]
    folder = LAB / "runs" / run_id
    folder.mkdir(parents=True)
    for name, text in files.items():
        (folder / name).write_text(text, encoding="utf-8", newline="\n")
    revision = snapshot(folder, run_id, parent)
    with db() as conn:
        conn.execute("""INSERT INTO runs(id,started,status,config,protocol,revision,parent)
                        VALUES(?,?,'running',?,?,?,?)""",
                     (run_id, datetime.now(timezone.utc).isoformat(), config, protocol, revision, parent))
    start = time.monotonic()
    status, error, scores = "failed", None, {}
    try:
        result = train(folder, device, timeout)
        if any((folder / name).read_bytes() != text.encode() for name, text in files.items()):
            raise ValueError("训练期间实验文件发生变化")
        scores = result.model_dump()
        if compare_only:
            status = "compared"
        elif not best or result.val_mae < best["val_mae"]:
            keep(revision)
            status = "kept"
        else:
            status = "reverted"
    except subprocess.TimeoutExpired:
        status, error = "timeout", "训练超时，已停止"
    except Exception as exc:
        error = f"{type(exc).__name__}: {str(exc)[:200]}"
    except KeyboardInterrupt:
        status = "interrupted"
        raise
    finally:
        if status != "kept":
            revert(parent)
        with db() as conn:
            conn.execute("""UPDATE runs SET status=?, seconds=?, val_mae=?, val_rmse=?,
                         device=?, error=? WHERE id=?""",
                         (status, round(time.monotonic()-start, 3), scores.get("val_mae"),
                          scores.get("val_rmse"), scores.get("device"), error, run_id))
    return history(1)[0] | {"previous_mae": best["val_mae"] if best else None}
