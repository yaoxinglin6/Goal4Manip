"""Stage 1 Goal Horizon Extractor & Closed-Loop Oracle Progress Matcher.

Implements all Stage 1 goal-conditioning horizons on RoboDojo HDF5 trajectories:
  - none            (Exp 0.1): No goal image baseline
  - fixed_half      (Exp 1.1): Fixed short horizon t + H // 2 (chunk midpoint)
  - fixed_chunk     (Exp 1.2): Fixed aligned horizon t + H (chunk endpoint)
  - kinematic_kf    (Exp 1.3): Next physical kinematic keyframe (gripper switch or EE speed zero-point)
                               with advance threshold delta to prevent boundary stalling
  - semantic_subtask(Exp 1.4): Current atomic semantic subtask end-frame with advance threshold delta
  - dual_scale      (Exp 1.5): Dual-scale [local goal (kinematic_kf / fixed_chunk), semantic_subtask]
"""

from __future__ import annotations

import bisect
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import cv2
import h5py
import numpy as np

GoalMode = Literal[
    "none",
    "fixed_half",
    "fixed_chunk",
    "kinematic_kf",
    "semantic_subtask",
    "dual_scale",
    "dual_scale_chunk",
]


def decode_jpeg_bytes(buf: bytes | np.bytes_ | np.ndarray) -> np.ndarray:
    """Decode stored HDF5 camera bytes to RGB uint8 (H, W, 3)."""
    if isinstance(buf, np.ndarray) and buf.ndim == 3:
        return buf
    raw = bytes(buf)
    arr = np.frombuffer(raw, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("Failed to decode JPEG image bytes from HDF5.")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


@dataclass
class EpisodeGoalSchedule:
    """Precomputed keyframe & subtask boundary indices for one trajectory."""

    num_frames: int
    kinematic_keyframes: list[int]  # Exp 1.3 sorted frame indices (includes T-1)
    semantic_subtasks: list[int]    # Exp 1.4 sorted frame indices (includes T-1)


def extract_episode_schedule(
    left_gripper: np.ndarray,
    right_gripper: np.ndarray,
    left_ee_pos: np.ndarray,
    right_ee_pos: np.ndarray,
    *,
    grip_thresh: float = 0.5,
    min_kf_gap: int = 10,
    min_subtask_gap: int = 20,
    place_settle_frames: int = 3,
) -> EpisodeGoalSchedule:
    """Extract physical kinematic keyframes (Exp 1.3) and semantic subtask end-frames (Exp 1.4).

    1. Physical Kinematic Keyframes (Exp 1.3):
       - Gripper open/close state transitions (|diff(g > 0.5)| > 0) on either arm.
       - End-effector speed turnaround / near-zero local minima (e.g. bottom of button press
         or contact pause after active motion where arm Z reaches local extremum / speed dips).
       - Always includes final frame T - 1.

    2. Semantic Subtask End-Frames (Exp 1.4):
       - Atomic skill completions: gripper release events (closed -> open, i.e., object placed
         on target mat or confirmation button press-and-release completed), shifted by
         +place_settle_frames so the block/button is visibly settled in the goal image,
         with the final event anchored to episode completion T - 1.
    """
    T = int(left_gripper.shape[0])
    lg = np.asarray(left_gripper).reshape(T)
    rg = np.asarray(right_gripper).reshape(T)
    lp = np.asarray(left_ee_pos).reshape(T, -1)[:, :3]
    rp = np.asarray(right_ee_pos).reshape(T, -1)[:, :3]

    lg_open = (lg > grip_thresh).astype(np.int32)
    rg_open = (rg > grip_thresh).astype(np.int32)

    # 1. Gripper transitions (close: 1->0 => diff == -1; open/release: 0->1 => diff == +1)
    l_diff = np.diff(lg_open, prepend=lg_open[0])
    r_diff = np.diff(rg_open, prepend=rg_open[0])

    grip_switches = sorted(set(np.where((l_diff != 0) | (r_diff != 0))[0].tolist()))
    release_events = sorted(set(np.where((l_diff > 0) | (r_diff > 0))[0].tolist()))

    # 2. End-effector velocity zero / turnaround points (e.g., button-press bottom Z minimum)
    l_vel = np.linalg.norm(np.diff(lp, axis=0, prepend=lp[:1]), axis=-1)
    r_vel = np.linalg.norm(np.diff(rp, axis=0, prepend=rp[:1]), axis=-1)
    max_vel = np.maximum(l_vel, r_vel)
    # Smooth speed with 3-frame box filter
    kernel = np.ones(3, dtype=np.float64) / 3.0
    smooth_vel = np.convolve(max_vel, kernel, mode="same")

    vel_turnarounds: list[int] = []
    # Detect local speed minima / Z-press bottoms inside closed-gripper intervals or active motion
    for idx in range(5, T - 5):
        # Local minimum in smoothed speed OR local minimum in Z while pressing button (both grippers closed/one closed near button)
        is_speed_min = (
            smooth_vel[idx] <= smooth_vel[idx - 1]
            and smooth_vel[idx] <= smooth_vel[idx + 1]
            and smooth_vel[idx] < 0.0035
            and np.max(smooth_vel[max(0, idx - 12) : min(T, idx + 12)]) > 0.008
        )
        # Also detect button press apex (lowest Z of active closed arm)
        l_z_min = (lg_open[idx] == 0) and (lp[idx, 2] <= np.min(lp[idx - 5 : idx + 6, 2])) and (lp[idx, 2] < 0.82)
        r_z_min = (rg_open[idx] == 0) and (rp[idx, 2] <= np.min(rp[idx - 5 : idx + 6, 2])) and (rp[idx, 2] < 0.82)
        if is_speed_min or l_z_min or r_z_min:
            vel_turnarounds.append(idx)

    # Merge & deduplicate kinematic keyframes (priority to exact gripper switches, then velocity minima)
    kf_set = list(grip_switches)
    for v_idx in vel_turnarounds:
        if all(abs(v_idx - existing) >= min_kf_gap for existing in kf_set):
            kf_set.append(v_idx)
    kf_sorted = sorted(kf_set)

    # Merge overly close keyframes (< min_kf_gap)
    kinematic_kfs: list[int] = []
    for k in kf_sorted:
        if not kinematic_kfs or (k - kinematic_kfs[-1]) >= min_kf_gap:
            kinematic_kfs.append(int(k))
    if not kinematic_kfs or (T - 1 - kinematic_kfs[-1]) >= min_kf_gap // 2:
        kinematic_kfs.append(T - 1)
    else:
        kinematic_kfs[-1] = T - 1

    # 3. Semantic Subtask End-Frames: settled release milestones + final home T - 1
    subtasks: list[int] = []
    for r_idx in release_events:
        settled = min(T - 1, int(r_idx + place_settle_frames))
        if not subtasks or (settled - subtasks[-1]) >= min_subtask_gap:
            subtasks.append(settled)
    if not subtasks:
        subtasks = [T - 1]
    elif (T - 1 - subtasks[-1]) < 40:
        # Final button release + arm return to origin belongs to the final subtask completion
        subtasks[-1] = T - 1
    else:
        subtasks.append(T - 1)

    return EpisodeGoalSchedule(
        num_frames=T,
        kinematic_keyframes=kinematic_kfs,
        semantic_subtasks=subtasks,
    )


def _next_milestone(milestones: list[int], t: int, T: int, advance_delta: int) -> int:
    """Return first milestone >= t + advance_delta (anti-stall lookahead), clamped to T - 1."""
    target_min = t + advance_delta
    pos = bisect.bisect_left(milestones, target_min)
    if pos < len(milestones):
        return int(milestones[pos])
    return T - 1


def resolve_goal_indices(
    t: int,
    schedule: EpisodeGoalSchedule,
    goal_mode: GoalMode,
    *,
    chunk_horizon: int,
    advance_delta: int = 5,
) -> list[int]:
    """Return 0, 1, or 2 goal frame indices in [0, T-1] for timestep t."""
    T = schedule.num_frames
    if goal_mode == "none":
        return []
    if goal_mode == "fixed_half":
        return [min(T - 1, t + max(1, chunk_horizon // 2))]
    if goal_mode == "fixed_chunk":
        return [min(T - 1, t + chunk_horizon)]
    if goal_mode == "kinematic_kf":
        return [_next_milestone(schedule.kinematic_keyframes, t, T, advance_delta)]
    if goal_mode == "semantic_subtask":
        return [_next_milestone(schedule.semantic_subtasks, t, T, advance_delta)]
    if goal_mode == "dual_scale":
        # Local kinematic keyframe + global subtask end-frame
        g_local = _next_milestone(schedule.kinematic_keyframes, t, T, advance_delta)
        g_sub = _next_milestone(schedule.semantic_subtasks, t, T, advance_delta)
        return [g_local, g_sub]
    if goal_mode == "dual_scale_chunk":
        # Local chunk-aligned t+H + global subtask end-frame
        g_local = min(T - 1, t + chunk_horizon)
        g_sub = _next_milestone(schedule.semantic_subtasks, t, T, advance_delta)
        return [g_local, g_sub]
    raise ValueError(f"Unknown goal_mode: {goal_mode!r}")


class OracleReferenceBank:
    """Unseen demonstration reference bank for closed-loop Stage 1 Oracle Goal evaluation.

    - At episode start (t=0), matches the live initial head-camera image against the initial
      frames (crop around table workspace) of unseen reference trajectories so the selected
      reference trajectory has the exact same initial object/mat layout.
    - At each closed-loop rollout step, aligns current robot progress monotonically within a
      forward window using combined robot state (joint / EEF + grippers) + downsampled head-cam
      visual similarity, then queries `resolve_goal_indices` to return the Oracle Goal RGB(s).
    """

    def __init__(self, hdf5_paths: list[str | Path]):
        if not hdf5_paths:
            raise ValueError("OracleReferenceBank requires at least one reference HDF5 file.")
        self.episodes: list[dict] = []
        for p in sorted(hdf5_paths):
            with h5py.File(p, "r") as f:
                lg = f["state/left_ee_joint_states"][:, 0].astype(np.float32)
                rg = f["state/right_ee_joint_states"][:, 0].astype(np.float32)
                lp = f["state/left_ee_poses"][:, :3].astype(np.float32)
                rp = f["state/right_ee_poses"][:, :3].astype(np.float32)
                lj = f["state/left_arm_joint_states"][:].astype(np.float32)
                rj = f["state/right_arm_joint_states"][:].astype(np.float32)
                joint14 = np.concatenate([lj, lg[:, None], rj, rg[:, None]], axis=-1)
                eef8 = np.concatenate([lp, lg[:, None], rp, rg[:, None]], axis=-1)
                sched = extract_episode_schedule(lg, rg, lp, rp)

                raw_head = [bytes(b) for b in f["vision/cam_head/colors"][:]]
                img0 = decode_jpeg_bytes(raw_head[0])
                # Downsampled thumbnails for fast online progress matching (64x64 float32 in [0,1])
                thumbs = np.stack(
                    [
                        cv2.resize(decode_jpeg_bytes(b), (64, 64), interpolation=cv2.INTER_AREA).astype(np.float32)
                        / 255.0
                        for b in raw_head
                    ],
                    axis=0,
                )
                self.episodes.append(
                    {
                        "path": str(p),
                        "schedule": sched,
                        "joint14": joint14,
                        "eef8": eef8,
                        "raw_head": raw_head,
                        "img0_crop": self._workspace_crop(img0),
                        "thumbs": thumbs,
                    }
                )
        # Per-env tracking state for batched or single-env rollout
        self._env_state: dict[int, dict] = {}

    @staticmethod
    def _workspace_crop(img_rgb: np.ndarray) -> np.ndarray:
        """Crop table workspace region (mats + blocks) at 96x96 float32 for initial layout matching."""
        h, w = img_rgb.shape[:2]
        crop = img_rgb[int(h * 0.25) : int(h * 0.85), int(w * 0.15) : int(w * 0.85)]
        return cv2.resize(crop, (96, 96), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0

    def reset_env(self, env_idx: int = 0) -> None:
        self._env_state.pop(env_idx, None)

    def reset_all(self) -> None:
        self._env_state.clear()

    def get_goal_images(
        self,
        cam_head_rgb: np.ndarray,
        *,
        goal_mode: GoalMode,
        chunk_horizon: int,
        advance_delta: int = 5,
        joint14: np.ndarray | None = None,
        eef8: np.ndarray | None = None,
        env_idx: int = 0,
    ) -> list[np.ndarray]:
        """Return list of Oracle Goal RGB uint8 images (same HxWx3 as reference cam_head) for live obs."""
        if goal_mode == "none":
            return []

        st = self._env_state.get(env_idx)
        # Detect new episode if uninitialized (reset_all() is called between episode batches)
        if st is None:
            q_crop = self._workspace_crop(cam_head_rgb)
            best_ep_idx = int(
                np.argmin([np.mean((ep["img0_crop"] - q_crop) ** 2) for ep in self.episodes])
            )
            st = {"ep_idx": best_ep_idx, "cur_t": 0}
            self._env_state[env_idx] = st

        ep = self.episodes[st["ep_idx"]]
        T = ep["schedule"].num_frames
        lo = max(0, st["cur_t"] - 3)
        hi = min(T, st["cur_t"] + max(35, int(chunk_horizon) + 15))
        if hi <= lo:
            lo, hi = 0, T

        # Compute combined visual + proprioceptive distance in monotonic forward window [lo, hi)
        q_thumb = cv2.resize(cam_head_rgb, (64, 64), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        vis_cost = np.mean((ep["thumbs"][lo:hi] - q_thumb[None]) ** 2, axis=(1, 2, 3))

        state_cost = np.zeros_like(vis_cost)
        if joint14 is not None:
            j = np.asarray(joint14, dtype=np.float32).reshape(-1)[:14]
            # Weight gripper dims (6, 13) strongly so phase switches align sharply
            w = np.ones(14, dtype=np.float32) * 0.15
            w[[6, 13]] = 1.5
            state_cost = np.mean(((ep["joint14"][lo:hi] - j[None]) ** 2) * w[None], axis=1)
        elif eef8 is not None:
            e = np.asarray(eef8, dtype=np.float32).reshape(-1)[:8]
            w = np.array([2.0, 2.0, 2.0, 1.5, 2.0, 2.0, 2.0, 1.5], dtype=np.float32)
            state_cost = np.mean(((ep["eef8"][lo:hi] - e[None]) ** 2) * w[None], axis=1)

        best_offset = int(np.argmin(vis_cost * 10.0 + state_cost))
        matched_t = max(st["cur_t"], lo + best_offset)
        st["cur_t"] = min(T - 1, matched_t)

        goal_idxs = resolve_goal_indices(
            st["cur_t"],
            ep["schedule"],
            goal_mode,
            chunk_horizon=chunk_horizon,
            advance_delta=advance_delta,
        )
        return [decode_jpeg_bytes(ep["raw_head"][idx]) for idx in goal_idxs]
