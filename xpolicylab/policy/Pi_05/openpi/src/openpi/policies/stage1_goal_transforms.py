"""Stage 1 Goal Image DataTransformFn for OpenPI (Pi_05) with Zero-Copy Mmap Support."""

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
