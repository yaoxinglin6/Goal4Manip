#!/usr/bin/env python3
"""Phase 2 10-Task Fast LeRobot Video + Parquet Downloader (Byte-Verified + Real-Time Progress).

Instead of downloading 420 GB of uncompressed/PNG-heavy raw HDF5s over the 50 Mbps gateway,
downloads ONLY the exact LeRobot v3.0 Parquet + AV1 MP4 chunks (~28 GB total, 15x smaller!)
covering episodes 0..69 (50 train + 20 unseen Oracle reference) across all 10 Stage 1 tasks.

Key reliability features:
  1. Queries exact remote file sizes via HfApi (hf-mirror.com).
  2. Cleans up any incomplete .aria2 partial HDF5 files from earlier interrupted runs.
  3. Slices pending files into small batches of 6 files per aria2c call so presigned S3/Xet
     URLs never expire, retrying automatically until 100% of files match exact remote byte size.
  4. Explicitly displays real-time progress via tqdm + aria2c --summary-interval=5.
"""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys
import time
import urllib.parse

from huggingface_hub import HfApi
import pyarrow.parquet as pq
from tqdm import tqdm

REPO_ID = "RoboDojo-Benchmark/RoboDojo"
META_DIR = Path("/data/yxl/cache/ms_lerobot_meta")
OUT_ROOT = Path("/data/yxl/datasets/lerobot_raw_v30")
LOG_DIR = Path("/data/yxl/logs")

TASK_INSTRUCTIONS_10 = {
    "organize_table": "Place the alarm clock on the drawer, put the figurine on the stand, place the mouse on the mouse pad, and push the keyboard into the frame.",
    "swap_blocks": "Swap the two blocks using the empty mat, pressing the button after each move.",
    "play_stacking_toy": "Place all stacking toy pieces onto the correct pegs.",
    "fill_egg_holder": "Place the four eggs from the basket into the egg holder, then close the lid.",
    "classify_objects": "Sort the objects by category into the three baskets.",
    "fill_pen_holder": "Hold the pen holder with one hand, place all pens into it with the other hand, then put it back down.",
    "put_bottles_into_dustbin": "Pick up the bottles and throw them into the dustbin, using handover when needed.",
    "pack_objects_into_box": "Place all the objects into the box with their front sides facing left.",
    "sort_nesting_dolls_by_size": "Arrange the five nesting dolls in a row from left to right, from smallest to largest.",
    "play_tic_tac_toe": "Play tic-tac-toe as the first player and fill the board with the opponent.",
}


def cleanup_partial_hdf5() -> None:
    """Remove any incomplete .aria2 partial HDF5 files so loaders never see truncated HDF5s."""
    for root in [Path("/data/yxl/datasets/RoboDojo/data/RoboDojo"), Path("/data/yxl/datasets/RoboDojo/oracle_ref_bank")]:
        if not root.exists():
            continue
        for aria_ctrl in root.rglob("*.hdf5.aria2"):
            h5_file = Path(str(aria_ctrl)[: -len(".aria2")])
            print(f"[CLEANUP] Removing incomplete partial HDF5: {h5_file}", flush=True)
            h5_file.unlink(missing_ok=True)
            aria_ctrl.unlink(missing_ok=True)


def collect_needed_repo_paths() -> list[str]:
    """Compute exact sorted list of repo-relative files needed for 10 tasks x 70 episodes."""
    j_eps = pq.read_table(META_DIR / "joint_eps.parquet").to_pylist()
    e_eps = pq.read_table(META_DIR / "ee_eps.parquet").to_pylist()

    needed: set[str] = {
        "data/RoboDojo_lerobot_v30_video/meta/info.json",
        "data/RoboDojo_lerobot_v30_video/meta/stats.json",
        "data/RoboDojo_lerobot_v30_video/meta/tasks.parquet",
        "data/RoboDojo_lerobot_v30_video/meta/episodes/chunk-000/file-000.parquet",
        "data/RoboDojo_ee_lerobot_v30_video/meta/info.json",
        "data/RoboDojo_ee_lerobot_v30_video/meta/stats.json",
        "data/RoboDojo_ee_lerobot_v30_video/meta/tasks.parquet",
        "data/RoboDojo_ee_lerobot_v30_video/meta/episodes/chunk-000/file-000.parquet",
    }

    # Put organize_table ep 1709's MP4s first so we can verify video frame slicing immediately!
    priority_paths: list[str] = []

    for tname, instr in TASK_INSTRUCTIONS_10.items():
        jm = [r for r in j_eps if r["tasks"] == [instr]]
        em = [r for r in e_eps if r["tasks"] == [instr]]
        if len(jm) < 70 or len(em) < 70:
            raise RuntimeError(f"Task {tname} matched fewer than 70 episodes: j={len(jm)}, e={len(em)}")

        # Include Parquet tables for all 10 tasks (tiny, ~350 MB total)
        for r in jm[:70]:
            dc, df = r["data/chunk_index"], r["data/file_index"]
            needed.add(f"data/RoboDojo_lerobot_v30_video/data/chunk-{dc:03d}/file-{df:03d}.parquet")
        for r in em[:70]:
            dc, df = r["data/chunk_index"], r["data/file_index"]
            needed.add(f"data/RoboDojo_ee_lerobot_v30_video/data/chunk-{dc:03d}/file-{df:03d}.parquet")

        # For swap_blocks, we already have all 50 train + 20 oracle HDF5s verified on disk;
        # still include swap_blocks MP4s ONLY if needed? Actually swap_blocks is only ~15 MP4s (~2.5 GB),
        # including all 10 tasks makes Pi_05 unified 500-ep video LeRobot dataset 100% native with 0 conversion!
        for idx, r in enumerate(jm[:70]):
            for cam in ["cam_high", "cam_left_wrist", "cam_right_wrist"]:
                vc = r[f"videos/observation.images.{cam}/chunk_index"]
                vf = r[f"videos/observation.images.{cam}/file_index"]
                vp = f"data/RoboDojo_lerobot_v30_video/videos/observation.images.{cam}/chunk-{vc:03d}/file-{vf:03d}.mp4"
                needed.add(vp)
                if tname == "organize_table" and idx == 9 and vp not in priority_paths:
                    priority_paths.append(vp)

    # Order: parquets/meta first, then priority_paths, then sorted remaining videos
    meta_and_pq = sorted(p for p in needed if not p.endswith(".mp4"))
    rest_mp4 = sorted(p for p in needed if p.endswith(".mp4") and p not in priority_paths)
    return meta_and_pq + priority_paths + rest_mp4


def query_remote_sizes(api: HfApi, needed_paths: list[str]) -> dict[str, int]:
    """Fetch exact byte sizes for all needed files from HuggingFace dataset tree."""
    needed_set = set(needed_paths)
    sizes: dict[str, int] = {}
    for sub in ["data/RoboDojo_lerobot_v30_video", "data/RoboDojo_ee_lerobot_v30_video"]:
        for item in api.list_repo_tree(repo_id=REPO_ID, repo_type="dataset", path_in_repo=sub, recursive=True):
            p = getattr(item, "path", None)
            sz = getattr(item, "size", None)
            if p in needed_set and sz is not None:
                sizes[p] = int(sz)
    missing = sorted(needed_set - set(sizes.keys()))
    if missing:
        raise FileNotFoundError(f"Could not find {len(missing)} paths in remote repo: {missing[:5]}")
    return sizes


def main() -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    cleanup_partial_hdf5()

    print(">>> [1/3] 计算 10 任务 (500 训练 + 200 Oracle 参考) 所需 LeRobot Parquet + MP4 清单...", flush=True)
    ordered_paths = collect_needed_repo_paths()
    api = HfApi(endpoint="https://hf-mirror.com")
    remote_sizes = query_remote_sizes(api, ordered_paths)

    total_gb = sum(remote_sizes.values()) / (1024**3)
    print(f">>> [2/3] 共命中 {len(ordered_paths)} 个文件，总计仅 {total_gb:.2f} GB (相比 420 GB 原始 HDF5 缩减 14 倍!)", flush=True)

    batch_size = 6
    round_idx = 0
    pbar = tqdm(total=len(ordered_paths), desc="Phase 2 LeRobot Download", unit="file")

    while True:
        round_idx += 1
        todo: list[tuple[str, int, Path]] = []
        for rpath in ordered_paths:
            dst = OUT_ROOT / rpath
            sz = remote_sizes[rpath]
            if dst.exists() and not Path(str(dst) + ".aria2").exists() and dst.stat().st_size == sz:
                continue
            todo.append((rpath, sz, dst))

        done_cnt = len(ordered_paths) - len(todo)
        pbar.n = done_cnt
        pbar.refresh()

        if not todo:
            break

        chunk = todo[:batch_size]
        rem_gb = sum(sz for _, sz, _ in todo) / (1024**3)
        print(
            f"\n>>> [Round {round_idx}] 已校验通过 {done_cnt}/{len(ordered_paths)} 个文件 | 剩余 {len(todo)} 个 ({rem_gb:.2f} GB) | 本批拉取 {len(chunk)} 个...",
            flush=True,
        )

        manifest = LOG_DIR / "aria2_phase2_lerobot_chunk.txt"
        lines = []
        for rpath, _, dst in chunk:
            dst.parent.mkdir(parents=True, exist_ok=True)
            quoted = urllib.parse.quote(rpath, safe="/")
            hf_url = f"https://hf-mirror.com/datasets/{REPO_ID}/resolve/main/{quoted}"
            lines.append(f"{hf_url}\n  dir={dst.parent}\n  out={dst.name}\n")
        manifest.write_text("".join(lines), encoding="utf-8")

        cmd = [
            "aria2c",
            "-c",
            "-j",
            "3",
            "-x",
            "8",
            "-s",
            "8",
            "-k",
            "1M",
            "--connect-timeout=10",
            "--timeout=20",
            "--retry-wait=2",
            "--max-tries=5",
            "--file-allocation=none",
            "--summary-interval=5",
            "--console-log-level=notice",
            "-i",
            str(manifest),
        ]
        rc = subprocess.run(cmd, check=False).returncode
        if rc != 0:
            time.sleep(2.0)

    pbar.close()
    (LOG_DIR / "done_phase2_lerobot_dl.flag").write_text("OK", encoding="utf-8")
    print("\n=== [3/3] Phase 2 全部 10 任务 LeRobot Parquet + MP4 100% 字节校验下载完成! ===", flush=True)


if __name__ == "__main__":
    main()
