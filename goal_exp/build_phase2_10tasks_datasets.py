#!/usr/bin/env python3
"""Phase 2 10-Task Dataset Materializer (HDF5 + Oracle Bank + LeRobot v3.0 + Norm Stats).

Once `/data/yxl/logs/done_phase2_lerobot_dl.flag` is "OK" (all 184 Parquet + AV1 MP4 chunks
verified on disk), this script runs across CPU workers to materialize:
  1. Native RoboDojo HDF5 training episodes (0000000..0000049) for all 10 tasks under
     `/data/yxl/datasets/RoboDojo/data/RoboDojo/<task>/arx_x5/data/` (verified via OpenWAM's
     `validate_robodojo_episode` and encoded with `encode_image_bit` carrying XPL-RGB1).
  2. Unseen Oracle Reference Bank HDF5 episodes (0000050..0000069) for all 10 tasks under
     `/data/yxl/datasets/RoboDojo/oracle_ref_bank/<task>/`.
  3. Unified 500-episode fast in-Parquet JPEG LeRobot v3.0 dataset for Pi_05 under
     `/data/yxl/datasets/lerobot_cache/RoboDojo-cotrain10-arx_x5-joint` +
     `/data/yxl/datasets/lerobot_cache/cotrain10_head_jpegs_500ep.pkl` +
     `/data/yxl/datasets/lerobot_cache/pi05_norm_stats/cotrain10_joint/norm_stats.json`.
  4. Pooled 10-task OpenWAM EEF20 normalization stats under
     `/data/yxl/datasets/RoboDojo/data/RoboDojo/meta/robodojo_normalization_stats.npy`.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import os
from pathlib import Path
import pickle
import shutil
import sys
import tempfile
import time

import av
import h5py
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from tqdm import tqdm

sys.path.insert(0, "/data/yxl/repos/RoboDojo")
sys.path.insert(0, "/data/yxl/repos/RoboDojo/XPolicyLab/policy/OpenWAM/OpenWAM")
sys.path.insert(0, "/data/yxl/repos/goal_exp")

from XPolicyLab.utils.process_data import encode_image_bit
from openwam.dataloader.robodojo import ensure_robodojo_stats, validate_robodojo_episode
from stage1_goals import extract_episode_schedule

RAW_V30_ROOT = Path("/data/yxl/datasets/lerobot_raw_v30")
JOINT_V30 = RAW_V30_ROOT / "data/RoboDojo_lerobot_v30_video"
EE_V30 = RAW_V30_ROOT / "data/RoboDojo_ee_lerobot_v30_video"

HDF5_TRAIN_ROOT = Path("/data/yxl/datasets/RoboDojo/data/RoboDojo")
ORACLE_BANK_ROOT = Path("/data/yxl/datasets/RoboDojo/oracle_ref_bank")
LEROBOT_OUT_DIR = Path("/data/yxl/datasets/lerobot_cache/RoboDojo-cotrain10-arx_x5-joint")
GOAL_PKL_OUT = Path("/data/yxl/datasets/lerobot_cache/cotrain10_head_jpegs_500ep.pkl")
PI05_NORM_OUT = Path("/data/yxl/datasets/lerobot_cache/pi05_norm_stats/cotrain10_joint/norm_stats.json")
TEMPLATE_PARQUET = Path(
    "/data/yxl/datasets/lerobot_cache/RoboDojo-swap_blocks-arx_x5-joint/data/chunk-000/file-000.parquet"
)
TEMPLATE_EP_PARQUET = Path(
    "/data/yxl/datasets/lerobot_cache/RoboDojo-swap_blocks-arx_x5-joint/meta/episodes/chunk-000/file-000.parquet"
)
TEMPLATE_INFO_JSON = Path(
    "/data/yxl/datasets/lerobot_cache/RoboDojo-swap_blocks-arx_x5-joint/meta/info.json"
)
TEMPLATE_STATS_JSON = Path(
    "/data/yxl/datasets/lerobot_cache/RoboDojo-swap_blocks-arx_x5-joint/meta/stats.json"
)

TASKS_ORDERED_10 = [
    ("organize_table", "Place the alarm clock on the drawer, put the figurine on the stand, place the mouse on the mouse pad, and push the keyboard into the frame."),
    ("swap_blocks", "Swap the two blocks using the empty mat, pressing the button after each move."),
    ("play_stacking_toy", "Place all stacking toy pieces onto the correct pegs."),
    ("fill_egg_holder", "Place the four eggs from the basket into the egg holder, then close the lid."),
    ("classify_objects", "Sort the objects by category into the three baskets."),
    ("fill_pen_holder", "Hold the pen holder with one hand, place all pens into it with the other hand, then put it back down."),
    ("put_bottles_into_dustbin", "Pick up the bottles and throw them into the dustbin, using handover when needed."),
    ("pack_objects_into_box", "Place all the objects into the box with their front sides facing left."),
    ("sort_nesting_dolls_by_size", "Arrange the five nesting dolls in a row from left to right, from smallest to largest."),
    ("play_tic_tac_toe", "Play tic-tac-toe as the first player and fill the board with the opponent."),
]


def is_valid_complete_hdf5(path: Path) -> bool:
    if not path.is_file() or Path(str(path) + ".aria2").exists():
        return False
    try:
        validate_robodojo_episode(path)
        with h5py.File(path, "r") as f:
            return "state/left_arm_joint_states" in f and "action/left_arm_joint_states" in f
    except Exception:
        return False


def write_episode_hdf5(
    dst_path: Path,
    instruction: str,
    j_state: np.ndarray,
    j_act: np.ndarray,
    e_state: np.ndarray,
    e_act: np.ndarray,
    cam_jpegs: dict[str, list[bytes]],
) -> None:
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dst_path.with_suffix(".tmp.hdf5")
    T = int(j_state.shape[0])
    str_dt = h5py.string_dtype(encoding="ascii")

    with h5py.File(tmp_path, "w") as f:
        f.create_dataset("instruction", data=instruction, dtype=str_dt)
        f.create_dataset("data_format_version", data="1.0", dtype=str_dt)
        info_grp = f.create_group("additional_info")
        info_grp.create_dataset("frequency", data=np.int64(25))

        st = f.create_group("state")
        st.create_dataset("left_arm_joint_states", data=j_state[:, 0:6].astype(np.float64))
        st.create_dataset("left_ee_joint_states", data=j_state[:, 6:7].astype(np.float64))
        st.create_dataset("right_arm_joint_states", data=j_state[:, 7:13].astype(np.float64))
        st.create_dataset("right_ee_joint_states", data=j_state[:, 13:14].astype(np.float64))
        st.create_dataset("left_ee_poses", data=e_state[:, 0:7].astype(np.float64))
        st.create_dataset("right_ee_poses", data=e_state[:, 8:15].astype(np.float64))

        ac = f.create_group("action")
        ac.create_dataset("left_arm_joint_states", data=j_act[:, 0:6].astype(np.float64))
        ac.create_dataset("left_ee_joint_states", data=j_act[:, 6:7].astype(np.float64))
        ac.create_dataset("right_arm_joint_states", data=j_act[:, 7:13].astype(np.float64))
        ac.create_dataset("right_ee_joint_states", data=j_act[:, 13:14].astype(np.float64))
        ac.create_dataset("left_ee_poses", data=e_act[:, 0:7].astype(np.float64))
        ac.create_dataset("right_ee_poses", data=e_act[:, 8:15].astype(np.float64))

        vis = f.create_group("vision")
        cam_map = {
            "cam_head": cam_jpegs["cam_high"],
            "cam_left_wrist": cam_jpegs["cam_left_wrist"],
            "cam_right_wrist": cam_jpegs["cam_right_wrist"],
        }
        for h5_cam, j_list in cam_map.items():
            assert len(j_list) == T, f"{h5_cam} len {len(j_list)} != {T}"
            max_b = max(len(b) for b in j_list)
            cg = vis.create_group(h5_cam)
            cg.create_dataset("colors", data=np.asarray(j_list, dtype=f"|S{max_b}"))
            cg.create_dataset("shape", data=np.array([480, 640, 3], dtype=np.int64))

    validate_robodojo_episode(tmp_path)
    os.replace(tmp_path, dst_path)


class MP4FrameCache:
    """Decodes each AV1 MP4 sequentially at most once per worker and caches XPL-RGB1 JPEG bytes by 25-FPS frame index."""

    def __init__(self) -> None:
        self._cur_path: Path | None = None
        self._cur_frames: dict[int, bytes] = {}

    def slice_episode_jpegs(
        self,
        mp4_path: Path,
        from_ts: float,
        ep_len: int,
        needed_pts_by_mp4: set[int] | None = None,
    ) -> list[bytes]:
        if self._cur_path != mp4_path:
            self._cur_frames.clear()
            container = av.open(str(mp4_path))
            tb = float(container.streams.video[0].time_base)
            max_needed = max(needed_pts_by_mp4) if needed_pts_by_mp4 else None
            for frame in container.decode(video=0):
                pts_idx = int(round(float(frame.pts * tb) * 25.0))
                if max_needed is not None and pts_idx > max_needed + 1:
                    break
                if needed_pts_by_mp4 is not None and (
                    pts_idx not in needed_pts_by_mp4
                    and (pts_idx - 1) not in needed_pts_by_mp4
                    and (pts_idx + 1) not in needed_pts_by_mp4
                ):
                    continue
                rgb = frame.to_ndarray(format="rgb24")
                self._cur_frames[pts_idx] = encode_image_bit(rgb, quality=92)
            container.close()
            self._cur_path = mp4_path

        start_idx = int(round(from_ts * 25.0))
        out: list[bytes] = []
        for k in range(ep_len):
            idx = start_idx + k
            if idx not in self._cur_frames:
                nearest = min(self._cur_frames.keys(), key=lambda x: abs(x - idx))
                if abs(nearest - idx) > 1:
                    raise KeyError(f"Frame idx {idx} missing in {mp4_path} (nearest={nearest})")
                out.append(self._cur_frames[nearest])
            else:
                out.append(self._cur_frames[idx])
        return out


def process_single_task_hdf5(task_idx: int, task_name: str, instruction: str, max_eps: int = 70) -> str:
    """Worker: materialize 0..49 train HDF5s + 50..69 unseen Oracle HDF5s for one task."""
    j_eps_all = pq.read_table(JOINT_V30 / "meta/episodes/chunk-000/file-000.parquet").to_pylist()
    e_eps_all = pq.read_table(EE_V30 / "meta/episodes/chunk-000/file-000.parquet").to_pylist()
    jm = [r for r in j_eps_all if r["tasks"] == [instruction]][:max_eps]
    em = [r for r in e_eps_all if r["tasks"] == [instruction]][:max_eps]

    # Precompute needed PTS indices per MP4 so episodes 70..99 or neighboring tasks are never JPEG-encoded
    needed_pts: dict[Path, set[int]] = {}
    for jr in jm:
        ep_len = int(jr["length"])
        for cam in ("cam_high", "cam_left_wrist", "cam_right_wrist"):
            vc = int(jr[f"videos/observation.images.{cam}/chunk_index"])
            vf = int(jr[f"videos/observation.images.{cam}/file_index"])
            fts = float(jr[f"videos/observation.images.{cam}/from_timestamp"])
            mp4_p = JOINT_V30 / f"videos/observation.images.{cam}/chunk-{vc:03d}/file-{vf:03d}.mp4"
            s_idx = int(round(fts * 25.0))
            needed_pts.setdefault(mp4_p, set()).update(range(s_idx, s_idx + ep_len))

    # Cache loaded Parquet data tables by (chunk, file)
    j_tables: dict[tuple[int, int], pa.Table] = {}
    e_tables: dict[tuple[int, int], pa.Table] = {}
    cam_caches = {c: MP4FrameCache() for c in ("cam_high", "cam_left_wrist", "cam_right_wrist")}

    built_cnt = 0
    skipped_cnt = 0
    for local_i, (jr, er) in enumerate(zip(jm, em)):
        if local_i < 50:
            dst = HDF5_TRAIN_ROOT / task_name / "arx_x5" / "data" / f"episode_{local_i:07d}.hdf5"
        else:
            dst = ORACLE_BANK_ROOT / task_name / f"episode_{local_i:07d}.hdf5"

        if is_valid_complete_hdf5(dst):
            skipped_cnt += 1
            continue

        j_key = (int(jr["data/chunk_index"]), int(jr["data/file_index"]))
        if j_key not in j_tables:
            j_tables[j_key] = pq.read_table(JOINT_V30 / f"data/chunk-{j_key[0]:03d}/file-{j_key[1]:03d}.parquet")
        e_key = (int(er["data/chunk_index"]), int(er["data/file_index"]))
        if e_key not in e_tables:
            e_tables[e_key] = pq.read_table(EE_V30 / f"data/chunk-{e_key[0]:03d}/file-{e_key[1]:03d}.parquet")

        ep_id_j = int(jr["episode_index"])
        ep_id_e = int(er["episode_index"])
        jt_sub = j_tables[j_key].filter(pc.equal(j_tables[j_key]["episode_index"], ep_id_j))
        et_sub = e_tables[e_key].filter(pc.equal(e_tables[e_key]["episode_index"], ep_id_e))

        j_state = np.stack(jt_sub["observation.state"].to_numpy())
        j_act = np.stack(jt_sub["action"].to_numpy())
        e_state = np.stack(et_sub["observation.state"].to_numpy())
        e_act = np.stack(et_sub["action"].to_numpy())
        ep_len = int(jr["length"])

        cam_jpegs: dict[str, list[bytes]] = {}
        for cam in ("cam_high", "cam_left_wrist", "cam_right_wrist"):
            vc = int(jr[f"videos/observation.images.{cam}/chunk_index"])
            vf = int(jr[f"videos/observation.images.{cam}/file_index"])
            fts = float(jr[f"videos/observation.images.{cam}/from_timestamp"])
            mp4_p = JOINT_V30 / f"videos/observation.images.{cam}/chunk-{vc:03d}/file-{vf:03d}.mp4"
            cam_jpegs[cam] = cam_caches[cam].slice_episode_jpegs(mp4_p, fts, ep_len, needed_pts.get(mp4_p))

        write_episode_hdf5(dst, instruction, j_state, j_act, e_state, e_act, cam_jpegs)
        built_cnt += 1

    return f"[{task_name}] HDF5 ready: built={built_cnt}, reused_valid={skipped_cnt}"


def build_unified_pi05_lerobot_and_stats() -> None:
    """Build 500-episode RoboDojo-cotrain10-arx_x5-joint + cotrain10_head_jpegs_500ep.pkl + norm_stats.json."""
    print("\n>>> [Step 2] 构建 Pi_05 10 任务联合 LeRobot 数据集 (500 条轨迹) + Goal 缓存 + 归一化统计量...", flush=True)
    data_schema = pq.read_schema(TEMPLATE_PARQUET)
    ep_schema = pq.read_schema(TEMPLATE_EP_PARQUET)
    ep_template_row = pq.read_table(TEMPLATE_EP_PARQUET).to_pylist()[0]

    if LEROBOT_OUT_DIR.exists():
        shutil.rmtree(LEROBOT_OUT_DIR)
    (LEROBOT_OUT_DIR / "data/chunk-000").mkdir(parents=True, exist_ok=True)
    (LEROBOT_OUT_DIR / "meta/episodes/chunk-000").mkdir(parents=True, exist_ok=True)

    goal_bank: list[dict] = []
    ep_meta_rows: list[dict] = []
    all_states_list: list[np.ndarray] = []
    all_delta_actions_list: list[np.ndarray] = []

    global_ep_idx = 0
    global_frame_idx = 0
    file_idx = 0
    batch_eps_per_file = 10

    buf_cols: dict[str, list] = {name: [] for name in data_schema.names}

    def flush_parquet_shard(f_idx: int) -> None:
        if not buf_cols["index"]:
            return
        arrays = [pa.array(buf_cols[col_name], type=data_schema.field(col_name).type) for col_name in data_schema.names]
        tbl = pa.Table.from_arrays(arrays, schema=data_schema)
        pq.write_table(tbl, LEROBOT_OUT_DIR / f"data/chunk-000/file-{f_idx:03d}.parquet")
        for k in buf_cols:
            buf_cols[k].clear()

    pbar = tqdm(total=500, desc="Building 500-ep LeRobot + Goal Bank", unit="ep")
    for task_idx, (task_name, instruction) in enumerate(TASKS_ORDERED_10):
        task_dir = HDF5_TRAIN_ROOT / task_name / "arx_x5" / "data"
        for local_i in range(50):
            h5_p = task_dir / f"episode_{local_i:07d}.hdf5"
            with h5py.File(h5_p, "r") as f:
                lj = f["state/left_arm_joint_states"][:].astype(np.float32)
                lg = f["state/left_ee_joint_states"][:].astype(np.float32).reshape(-1, 1)
                rj = f["state/right_arm_joint_states"][:].astype(np.float32)
                rg = f["state/right_ee_joint_states"][:].astype(np.float32).reshape(-1, 1)
                state14 = np.concatenate([lj, lg, rj, rg], axis=1)

                alj = f["action/left_arm_joint_states"][:].astype(np.float32)
                alg = f["action/left_ee_joint_states"][:].astype(np.float32).reshape(-1, 1)
                arj = f["action/right_arm_joint_states"][:].astype(np.float32)
                arg = f["action/right_ee_joint_states"][:].astype(np.float32).reshape(-1, 1)
                act14 = np.concatenate([alj, alg, arj, arg], axis=1)

                lp = f["state/left_ee_poses"][:, :3].astype(np.float32)
                rp = f["state/right_ee_poses"][:, :3].astype(np.float32)
                sched = extract_episode_schedule(lg[:, 0], rg[:, 0], lp, rp)

                head_jpegs = [bytes(b).rstrip(b"\0") for b in f["vision/cam_head/colors"][:]]
                lw_jpegs = [bytes(b).rstrip(b"\0") for b in f["vision/cam_left_wrist/colors"][:]]
                rw_jpegs = [bytes(b).rstrip(b"\0") for b in f["vision/cam_right_wrist/colors"][:]]

            T = int(state14.shape[0])
            goal_bank.append({"task": task_name, "schedule": sched, "head_jpegs": head_jpegs})
            all_states_list.append(state14)

            # Compute exact 50-step action chunks with delta joint actions (dims 0..5, 7..12) for Pi_05 norm_stats
            idx_grid = np.minimum(T - 1, np.arange(T)[:, None] + np.arange(50)[None, :])  # (T, 50)
            chunk_acts = act14[idx_grid].copy()  # (T, 50, 14)
            chunk_acts[:, :, 0:6] -= state14[:, None, 0:6]
            chunk_acts[:, :, 7:13] -= state14[:, None, 7:13]
            all_delta_actions_list.append(chunk_acts.reshape(-1, 14))

            cur_shard = global_ep_idx // batch_eps_per_file
            if cur_shard != file_idx:
                flush_parquet_shard(file_idx)
                file_idx = cur_shard

            ep_from = global_frame_idx
            for t in range(T):
                buf_cols["observation.state"].append(state14[t].tolist())
                buf_cols["action"].append(act14[t].tolist())
                buf_cols["observation.images.cam_high"].append({"bytes": head_jpegs[t], "path": f"frame_{t:06d}.jpg"})
                buf_cols["observation.images.cam_left_wrist"].append({"bytes": lw_jpegs[t], "path": f"frame_{t:06d}.jpg"})
                buf_cols["observation.images.cam_right_wrist"].append({"bytes": rw_jpegs[t], "path": f"frame_{t:06d}.jpg"})
                buf_cols["timestamp"].append(np.float32(t / 25.0))
                buf_cols["frame_index"].append(t)
                buf_cols["episode_index"].append(global_ep_idx)
                buf_cols["index"].append(global_frame_idx)
                buf_cols["task_index"].append(task_idx)
                global_frame_idx += 1

            row_meta = dict(ep_template_row)
            row_meta["episode_index"] = global_ep_idx
            row_meta["tasks"] = [instruction]
            row_meta["length"] = T
            row_meta["data/chunk_index"] = 0
            row_meta["data/file_index"] = file_idx
            row_meta["dataset_from_index"] = ep_from
            row_meta["dataset_to_index"] = global_frame_idx
            ep_meta_rows.append(row_meta)

            global_ep_idx += 1
            pbar.update(1)

    flush_parquet_shard(file_idx)
    pbar.close()

    # Write meta/episodes/chunk-000/file-000.parquet
    ep_arrays = [
        pa.array([r[col] for r in ep_meta_rows], type=ep_schema.field(col).type) for col in ep_schema.names
    ]
    pq.write_table(
        pa.Table.from_arrays(ep_arrays, schema=ep_schema),
        LEROBOT_OUT_DIR / "meta/episodes/chunk-000/file-000.parquet",
    )

    # Write meta/tasks.parquet (pandas-indexed by instruction string, matching LeRobot v3.0)
    import pandas as pd

    tasks_df = pd.DataFrame(
        {"task_index": list(range(len(TASKS_ORDERED_10)))},
        index=[instr for _, instr in TASKS_ORDERED_10],
    )
    tasks_df.to_parquet(LEROBOT_OUT_DIR / "meta/tasks.parquet")

    # Write meta/info.json & stats.json
    info = json.loads(TEMPLATE_INFO_JSON.read_text(encoding="utf-8"))
    info["total_episodes"] = 500
    info["total_frames"] = global_frame_idx
    info["total_tasks"] = 10
    info["fps"] = 25
    info["splits"] = {"train": "0:500"}
    (LEROBOT_OUT_DIR / "meta/info.json").write_text(json.dumps(info, indent=4), encoding="utf-8")
    shutil.copy2(TEMPLATE_STATS_JSON, LEROBOT_OUT_DIR / "meta/stats.json")

    # Save Goal schedule + head JPEG bank for Pi_05 InjectStage1GoalImages
    GOAL_PKL_OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(GOAL_PKL_OUT, "wb") as fp:
        pickle.dump(goal_bank, fp, protocol=pickle.HIGHEST_PROTOCOL)
    print(f">>> Saved 500-ep Goal Bank: {GOAL_PKL_OUT} ({GOAL_PKL_OUT.stat().st_size / (1024**3):.2f} GB)", flush=True)

    # Save exact Pi_05 quantile norm_stats.json
    cat_states = np.concatenate(all_states_list, axis=0)
    cat_acts = np.concatenate(all_delta_actions_list, axis=0)
    # Subsample at most 2,000,000 action rows evenly if huge so np.quantile finishes in <3s
    if cat_acts.shape[0] > 2_000_000:
        stride = cat_acts.shape[0] // 2_000_000
        cat_acts_q = cat_acts[::stride]
    else:
        cat_acts_q = cat_acts

    norm_payload = {
        "norm_stats": {
            "state": {
                "mean": np.mean(cat_states, axis=0).tolist(),
                "std": np.std(cat_states, axis=0).tolist(),
                "q01": np.quantile(cat_states, 0.01, axis=0).tolist(),
                "q99": np.quantile(cat_states, 0.99, axis=0).tolist(),
            },
            "actions": {
                "mean": np.mean(cat_acts, axis=0).tolist(),
                "std": np.std(cat_acts, axis=0).tolist(),
                "q01": np.quantile(cat_acts_q, 0.01, axis=0).tolist(),
                "q99": np.quantile(cat_acts_q, 0.99, axis=0).tolist(),
            },
        }
    }
    PI05_NORM_OUT.parent.mkdir(parents=True, exist_ok=True)
    PI05_NORM_OUT.write_text(json.dumps(norm_payload, indent=2), encoding="utf-8")
    print(f">>> Saved Pi_05 10-task norm_stats.json: {PI05_NORM_OUT}", flush=True)


def run_smoke_test_one() -> None:
    """Verify end-to-end HDF5 + OracleReferenceBank + LeRobot Parquet on organize_table ep 1709 right now."""
    from stage1_goals import OracleReferenceBank

    j_eps_all = pq.read_table(JOINT_V30 / "meta/episodes/chunk-000/file-000.parquet").to_pylist()
    e_eps_all = pq.read_table(EE_V30 / "meta/episodes/chunk-000/file-000.parquet").to_pylist()
    jr = [r for r in j_eps_all if r["episode_index"] == 1709][0]
    er = [r for r in e_eps_all if r["episode_index"] == 1709][0]

    jt = pq.read_table(JOINT_V30 / f"data/chunk-{jr['data/chunk_index']:03d}/file-{jr['data/file_index']:03d}.parquet")
    et = pq.read_table(EE_V30 / f"data/chunk-{er['data/chunk_index']:03d}/file-{er['data/file_index']:03d}.parquet")
    jt_sub = jt.filter(pc.equal(jt["episode_index"], 1709))
    et_sub = et.filter(pc.equal(et["episode_index"], 1709))

    j_state = np.stack(jt_sub["observation.state"].to_numpy())
    j_act = np.stack(jt_sub["action"].to_numpy())
    e_state = np.stack(et_sub["observation.state"].to_numpy())
    e_act = np.stack(et_sub["action"].to_numpy())

    cam_jpegs = {}
    cache = MP4FrameCache()
    for cam in ("cam_high", "cam_left_wrist", "cam_right_wrist"):
        vc = int(jr[f"videos/observation.images.{cam}/chunk_index"])
        vf = int(jr[f"videos/observation.images.{cam}/file_index"])
        fts = float(jr[f"videos/observation.images.{cam}/from_timestamp"])
        mp4_p = JOINT_V30 / f"videos/observation.images.{cam}/chunk-{vc:03d}/file-{vf:03d}.mp4"
        cam_jpegs[cam] = cache.slice_episode_jpegs(mp4_p, fts, int(jr["length"]))

    with tempfile.TemporaryDirectory(dir="/data/yxl/cache") as td:
        test_h5 = Path(td) / "episode_0000009.hdf5"
        write_episode_hdf5(test_h5, jr["tasks"][0], j_state, j_act, e_state, e_act, cam_jpegs)
        meta = validate_robodojo_episode(test_h5)
        bank = OracleReferenceBank([test_h5])
        goals = bank.get_goal_images(
            np.zeros((480, 640, 3), dtype=np.uint8),
            goal_mode="dual_scale",
            chunk_horizon=50,
            joint14=j_state[0],
        )
        print(
            f"[SMOKE-TEST PASS] test_h5 size={test_h5.stat().st_size/(1024**2):.1f} MiB, "
            f"meta={meta}, dual_scale_goals={[g.shape for g in goals]}",
            flush=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke-test-one", action="store_true")
    parser.add_argument("--wait-for-download", action="store_true")
    args = parser.parse_args()

    if args.smoke_test_one:
        run_smoke_test_one()
        return

    flag_path = Path("/data/yxl/logs/done_phase2_lerobot_dl.flag")
    if args.wait_for_download:
        print(">>> Waiting for /data/yxl/logs/done_phase2_lerobot_dl.flag == OK ...", flush=True)
        while not (flag_path.is_file() and flag_path.read_text(encoding="utf-8").strip() == "OK"):
            time.sleep(10.0)
        print(">>> Download flag OK detected! Starting 10-task dataset materialization...", flush=True)

    print(">>> [Step 1] 10 进程并行构建 10 任务 HDF5 (500 训练 + 200 Oracle 未见参考轨迹)...", flush=True)
    with ProcessPoolExecutor(max_workers=10) as ex:
        futs = {
            ex.submit(process_single_task_hdf5, idx, tname, instr, 70): tname
            for idx, (tname, instr) in enumerate(TASKS_ORDERED_10)
        }
        for fut in as_completed(futs):
            print("  " + fut.result(), flush=True)

    build_unified_pi05_lerobot_and_stats()

    print("\n>>> [Step 3] 重建 OpenWAM 10 任务联合 EEF20 归一化统计量...", flush=True)
    stale_stats = HDF5_TRAIN_ROOT / "meta" / "robodojo_normalization_stats.npy"
    stale_stats.unlink(missing_ok=True)
    stats_out = ensure_robodojo_stats(HDF5_TRAIN_ROOT, variant="sim", embodiment="arx_x5")
    print(f">>> OpenWAM 10-task stats ready: {stats_out}", flush=True)

    Path("/data/yxl/logs/done_phase2_10tasks_ready.flag").write_text("OK", encoding="utf-8")
    print("\n=== ALL PHASE 2 10-TASK DATASETS (OPENWAM + PI_05 + ORACLE BANK) 100% READY! ===", flush=True)


if __name__ == "__main__":
    main()
