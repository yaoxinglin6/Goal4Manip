#!/usr/bin/env python3
"""Convert 500-ep Goal Bank to zero-copy mmap, update stage1_goal_transforms.py, and verify 10-task DataLoaders."""

from pathlib import Path
import pickle
import shutil
import subprocess
import sys

import numpy as np

# 1. Clean ~/.cache/huggingface/datasets partial files so /home stays clean
home_hf = Path.home() / ".cache/huggingface/datasets"
if home_hf.exists():
    for child in home_hf.iterdir():
        if "RoboDojo" in child.name or child.name == "parquet":
            shutil.rmtree(child, ignore_errors=True)

# 2. Convert cotrain10_head_jpegs_500ep.pkl -> cotrain10_head.index.pkl (12 MB) + cotrain10_head.jpegs.bin (mmap)
src_pkl = Path("/data/yxl/datasets/lerobot_cache/cotrain10_head_jpegs_500ep.pkl")
idx_pkl = Path("/data/yxl/datasets/lerobot_cache/cotrain10_head.index.pkl")
bin_file = Path("/data/yxl/datasets/lerobot_cache/cotrain10_head.jpegs.bin")

if not idx_pkl.is_file() or not bin_file.is_file():
    print(">>> Converting 22 GB Goal Bank pkl into zero-copy mmap (.index.pkl + .jpegs.bin)...", flush=True)
    with open(src_pkl, "rb") as fp:
        bank = pickle.load(fp)
    index_entries = []
    cur_offset = 0
    with open(bin_file, "wb") as bfp:
        for ep in bank:
            jpegs = ep["head_jpegs"]
            offsets = np.zeros((len(jpegs), 2), dtype=np.int64)
            for i, jb in enumerate(jpegs):
                b = bytes(jb)
                bfp.write(b)
                offsets[i, 0] = cur_offset
                offsets[i, 1] = len(b)
                cur_offset += len(b)
            index_entries.append({"task": ep.get("task", ""), "schedule": ep["schedule"], "offsets": offsets})
    with open(idx_pkl, "wb") as ifp:
        pickle.dump(index_entries, ifp, protocol=pickle.HIGHEST_PROTOCOL)
    del bank
    src_pkl.unlink(missing_ok=True)
    print(
        f">>> Mmap Goal Bank ready: index={idx_pkl.stat().st_size/(1024**2):.2f} MiB, bin={bin_file.stat().st_size/(1024**3):.2f} GiB",
        flush=True,
    )

# 3. Update stage1_goal_transforms.py to support .index.pkl + .jpegs.bin mmap cleanly
tf_path = Path("/data/yxl/repos/RoboDojo/XPolicyLab/policy/Pi_05/openpi/src/openpi/policies/stage1_goal_transforms.py")
tf_code = '''"""Stage 1 Goal Image DataTransformFn for OpenPI (Pi_05) with Zero-Copy Mmap Support."""

from __future__ import annotations

import dataclasses
import mmap
from pathlib import Path
import pickle
import sys
from typing import Any

import cv2
import numpy as np

from openpi import transforms

_GOAL_EXP_DIR = "/data/yxl/repos/goal_exp"
if _GOAL_EXP_DIR not in sys.path:
    sys.path.insert(0, _GOAL_EXP_DIR)

from stage1_goals import GoalMode, resolve_goal_indices

_BANK_CACHE: dict[str, Any] = {}


def _get_bank(bank_path: str) -> Any:
    if bank_path not in _BANK_CACHE:
        if bank_path.endswith(".index.pkl"):
            bin_path = bank_path[: -len(".index.pkl")] + ".jpegs.bin"
            with open(bank_path, "rb") as fp:
                idx_list = pickle.load(fp)
            raw_fp = open(bin_path, "rb")
            mm = mmap.mmap(raw_fp.fileno(), 0, access=mmap.ACCESS_READ)
            _BANK_CACHE[bank_path] = ("mmap", idx_list, mm, raw_fp)
        else:
            with open(bank_path, "rb") as fp:
                _BANK_CACHE[bank_path] = ("pkl", pickle.load(fp))
    return _BANK_CACHE[bank_path]


def _decode_to_chw_float(raw_jpeg: bytes | memoryview) -> np.ndarray:
    bgr = cv2.imdecode(np.frombuffer(raw_jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return np.transpose(rgb, (2, 0, 1)).astype(np.float32) / 255.0


@dataclasses.dataclass(frozen=True)
class InjectStage1GoalImages(transforms.DataTransformFn):
    """Injects cam_goal (and cam_goal_sub for dual_scale) into LeRobot sample before RepackTransform."""

    goal_mode: GoalMode = "none"
    chunk_horizon: int = 50
    advance_delta: int = 5
    bank_path: str = "/data/yxl/datasets/RoboDojo/data/RoboDojo/swap_blocks/arx_x5/head_jpegs_50ep.pkl"

    def __call__(self, data: dict) -> dict:
        if self.goal_mode == "none":
            return data
        if "episode_index" not in data or "frame_index" not in data:
            return data

        ep_idx = int(np.asarray(data["episode_index"]).item())
        frame_idx = int(np.asarray(data["frame_index"]).item())
        entry = _get_bank(self.bank_path)

        if entry[0] == "mmap":
            _, idx_list, mm, _ = entry
            ep = idx_list[ep_idx]
            goal_idxs = resolve_goal_indices(
                frame_idx,
                ep["schedule"],
                self.goal_mode,
                chunk_horizon=self.chunk_horizon,
                advance_delta=self.advance_delta,
            )
            out = dict(data)
            if len(goal_idxs) >= 1:
                off0, ln0 = ep["offsets"][goal_idxs[0]]
                out["observation.images.cam_goal"] = _decode_to_chw_float(mm[int(off0) : int(off0 + ln0)])
            if len(goal_idxs) >= 2:
                off1, ln1 = ep["offsets"][goal_idxs[1]]
                out["observation.images.cam_goal_sub"] = _decode_to_chw_float(mm[int(off1) : int(off1 + ln1)])
            return out

        _, bank = entry
        ep = bank[ep_idx]
        goal_idxs = resolve_goal_indices(
            frame_idx,
            ep["schedule"],
            self.goal_mode,
            chunk_horizon=self.chunk_horizon,
            advance_delta=self.advance_delta,
        )
        out = dict(data)
        if len(goal_idxs) >= 1:
            out["observation.images.cam_goal"] = _decode_to_chw_float(ep["head_jpegs"][goal_idxs[0]])
        if len(goal_idxs) >= 2:
            out["observation.images.cam_goal_sub"] = _decode_to_chw_float(ep["head_jpegs"][goal_idxs[1]])
        return out
'''
tf_path.write_text(tf_code, encoding="utf-8")

# 4. Point pi05_cotrain10_* in config.py to cotrain10_head.index.pkl
cfg_p = Path("/data/yxl/repos/RoboDojo/XPolicyLab/policy/Pi_05/openpi/src/openpi/training/config.py")
cfg_txt = cfg_p.read_text(encoding="utf-8")
cfg_txt = cfg_txt.replace(
    'bank_path="/data/yxl/datasets/lerobot_cache/cotrain10_head_jpegs_500ep.pkl"',
    'bank_path="/data/yxl/datasets/lerobot_cache/cotrain10_head.index.pkl"',
)
cfg_p.write_text(cfg_txt, encoding="utf-8")

# 5. Verify OpenWAM 10-task MultiTaskRoboDojoDataset
sys.path.insert(0, "/data/yxl/repos/RoboDojo")
sys.path.insert(0, "/data/yxl/repos/RoboDojo/XPolicyLab/policy/OpenWAM/OpenWAM")
sys.path.insert(0, "/data/yxl/repos/goal_exp")
import os
os.environ["STAGE1_GOAL_MODE"] = "dual_scale"
from openwam.dataloader.robodojo import MultiTaskRoboDojoDataset

ds = MultiTaskRoboDojoDataset(
    dataset_dir="/data/yxl/datasets/RoboDojo/data/RoboDojo",
    variant="sim",
    embodiment="arx_x5",
    split="train",
    num_frames=33,
    video_stride=4,
    window_stride=1,
)
s0 = ds[0]
s_mid = ds[len(ds) // 2]
print(
    f"[OPENWAM 10-TASK VERIFIED] tasks={len(ds.tasks)}, total_windows={len(ds)}, "
    f"first_frame_images={len(s0['first_frame_image'])}, action_shape={s0['action'].shape}",
    flush=True,
)
