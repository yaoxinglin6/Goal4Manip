#!/usr/bin/env python3
"""Phase 2 10-Task Dataset & Unseen Oracle Reference Bank Downloader (Byte-Verified + Real-Time Progress).

Downloads for all 10 Stage 1 tasks (T01..T10) on arx_x5:
  1. Training split (50 episodes: 0000000..0000049) -> /data/yxl/datasets/RoboDojo/data/RoboDojo/<task>/arx_x5/data/
  2. Unseen Oracle ref bank (20 episodes: 0000050..0000069) -> /data/yxl/datasets/RoboDojo/oracle_ref_bank/<task>/
"""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys
import urllib.parse

from huggingface_hub import HfApi
from tqdm import tqdm

TASKS_10 = [
    "organize_table",             # T01
    "swap_blocks",                # T02
    "play_stacking_toy",          # T03
    "fill_egg_holder",            # T04
    "classify_objects",           # T05
    "fill_pen_holder",            # T06
    "put_bottles_into_dustbin",   # T07
    "pack_objects_into_box",      # T08
    "sort_nesting_dolls_by_size", # T09
    "play_tic_tac_toe",           # T10
]

REPO_ID = "RoboDojo-Benchmark/RoboDojo"
TRAIN_ROOT = Path("/data/yxl/datasets/RoboDojo")
ORACLE_ROOT = Path("/data/yxl/datasets/RoboDojo/oracle_ref_bank")
LOG_DIR = Path("/data/yxl/logs")


def ep_index(path_str: str) -> int | None:
    p = Path(path_str)
    if p.suffix != ".hdf5" or not p.stem.startswith("episode_"):
        return None
    try:
        return int(p.stem.split("_")[-1])
    except ValueError:
        return None


def sync_task(api: HfApi, task: str) -> bool:
    subpath = f"data/RoboDojo/{task}/arx_x5/data"
    print(f"\n>>> [{task}] 查询远端文件列表: {subpath}", flush=True)
    remote_files = [
        f for f in api.list_repo_tree(repo_id=REPO_ID, repo_type="dataset", path_in_repo=subpath, recursive=True)
        if getattr(f, "size", None) is not None and ep_index(f.path) is not None
    ]
    train_targets = [f for f in remote_files if 0 <= (ep_index(f.path) or -1) < 50]
    oracle_targets = [f for f in remote_files if 50 <= (ep_index(f.path) or -1) < 70]
    print(
        f">>> [{task}] 命中训练轨迹 {len(train_targets)} 条, Oracle 未见参考轨迹 {len(oracle_targets)} 条",
        flush=True,
    )

    for attempt in range(1, 7):
        todo: list[tuple[str, int, Path]] = []
        for f in train_targets:
            dst = TRAIN_ROOT / f.path
            if dst.exists() and not Path(str(dst) + ".aria2").exists() and dst.stat().st_size == f.size:
                continue
            todo.append((f.path, f.size, dst))
        for f in oracle_targets:
            dst = ORACLE_ROOT / task / Path(f.path).name
            if dst.exists() and not Path(str(dst) + ".aria2").exists() and dst.stat().st_size == f.size:
                continue
            todo.append((f.path, f.size, dst))

        total_cnt = len(train_targets) + len(oracle_targets)
        done_cnt = total_cnt - len(todo)
        todo_gb = sum(sz for _, sz, _ in todo) / (1024**3)
        print(
            f">>> [{task}] 第 {attempt} 轮校验: {done_cnt}/{total_cnt} 已就绪, 待下载 {len(todo)} 个 ({todo_gb:.2f} GB)",
            flush=True,
        )
        if not todo:
            return True

        manifest = LOG_DIR / f"aria2_phase2_{task}.txt"
        lines = []
        for rpath, _, dst in todo:
            dst.parent.mkdir(parents=True, exist_ok=True)
            quoted = urllib.parse.quote(rpath, safe="/")
            url = f"https://hf-mirror.com/datasets/{REPO_ID}/resolve/main/{quoted}"
            lines.append(f"{url}\n  dir={dst.parent}\n  out={dst.name}\n")
        manifest.write_text("".join(lines), encoding="utf-8")

        cmd = [
            "aria2c",
            "-c",
            "-x",
            "16",
            "-s",
            "16",
            "-j",
            "8",
            "-k",
            "1M",
            "--file-allocation=none",
            "--summary-interval=5",
            "--console-log-level=notice",
            "-i",
            str(manifest),
        ]
        subprocess.run(cmd, check=False)

    return False


def main() -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    api = HfApi(endpoint="https://hf-mirror.com")
    failed = []
    for task in tqdm(TASKS_10, desc="Phase 2 10-Task Download", unit="task"):
        if not sync_task(api, task):
            failed.append(task)
    if failed:
        (LOG_DIR / "done_phase2_10tasks.flag").write_text("FAIL:" + ",".join(failed), encoding="utf-8")
        print(f"[ERROR] 以下任务下载未全部通过字节校验: {failed}", flush=True)
        sys.exit(1)
    (LOG_DIR / "done_phase2_10tasks.flag").write_text("OK", encoding="utf-8")
    print("\n=== Phase 2 全部 10 个任务 (500 训练 + 200 Oracle 参考) 100% 字节校验完成! ===", flush=True)


if __name__ == "__main__":
    main()
