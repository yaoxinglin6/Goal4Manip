#!/usr/bin/env python3
"""Extract & compress representative rollout MP4s and multi-horizon goal frames for Goal4Manip GitHub Pages."""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import cv2
import h5py
import numpy as np
from tqdm import tqdm

sys.path.insert(0, "/data/yxl/repos/goal_exp")
from stage1_goals import extract_episode_schedule, resolve_goal_indices

EVAL_ROOT = Path("/data/yxl/eval_result/RoboDojo/swap_blocks")
DEMO_H5 = Path("/data/yxl/datasets/RoboDojo/data/RoboDojo/swap_blocks/arx_x5/data/episode_0000000.hdf5")
METRICS_JSON = Path("/data/yxl/logs/stage1_eval/report_assets/stage1_complete_metrics.json")
OUT_ROOT = Path("/data/yxl/logs/stage1_eval/site_media")

MATS_XY = [(260, 280), (320, 280), (380, 280)]
EXPS = ["exp01_none", "exp11_half", "exp12_chunk", "exp13_kf", "exp14_subtask", "exp15_dual"]


def mat_occ(bgr: np.ndarray) -> list[int]:
    b, g, r = bgr[:, :, 0], bgr[:, :, 1], bgr[:, :, 2]
    red = (r > 175) & (g < 75) & (b < 75)
    return [1 if int(red[my - 22 : my + 22, mx - 22 : mx + 22].sum()) >= 80 else 0 for mx, my in MATS_XY]


def inspect_episode_mp4(mp4_path: Path) -> dict[str, Any]:
    cap = cv2.VideoCapture(str(mp4_path))
    frs = []
    idx = 0
    timeline = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        if idx % 3 == 0:
            frs.append((idx, fr))
        idx += 1
    cap.release()
    total_frames = max(idx, 1)
    official_succ = "_succ" in mp4_path.name
    if not frs:
        return {"frames": total_frames, "max_stage": 3 if official_succ else 0, "timeline": []}

    s0 = tuple(mat_occ(frs[0][1]))
    empty0 = s0.index(0) if s0.count(1) == 2 else 1
    used0 = [i for i, v in enumerate(s0) if v == 1] if s0.count(1) == 2 else [0, 2]

    stage = 0
    m_freed = None
    m_other = None
    st_prev = None
    st_len = 0
    last_valid_occ = list(s0)

    for f_idx, fr in frs:
        occ = mat_occ(fr)
        st = tuple(occ)
        if sum(st) == 2:
            last_valid_occ = occ
            st_len = st_len + 1 if st == st_prev else 1
            st_prev = st
            if st_len >= 6:
                if stage == 0 and st[empty0] == 1 and sum(st[u] for u in used0) == 1:
                    m_freed = [u for u in used0 if st[u] == 0][0]
                    m_other = [u for u in used0 if st[u] == 1][0]
                    stage = 1
                elif stage == 1 and m_freed is not None and m_other is not None and st[empty0] == 1 and st[m_freed] == 1 and st[m_other] == 0:
                    stage = 2
                elif stage == 2 and st == s0:
                    stage = 3
        else:
            st_len = 0

        if f_idx % 12 == 0 or f_idx == frs[-1][0]:
            cur_st = 3 if (official_succ and f_idx >= total_frames - 18) else stage
            timeline.append([round(f_idx / max(total_frames - 1, 1), 3), last_valid_occ[0], last_valid_occ[1], last_valid_occ[2], cur_st])

    if official_succ:
        stage = 3
        if timeline:
            timeline[-1][4] = 3

    return {
        "frames": total_frames,
        "max_stage": stage,
        "official_succ": official_succ,
        "init_occ": list(s0),
        "timeline": timeline,
    }


def ep_num(p: Path) -> int:
    m = re.search(r"episode_(\d+)_", p.name)
    return int(m.group(1)) if m else -1


def compress_mp4(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-i",
        str(src),
        "-vf",
        "crop=480:360:80:100,scale=480:360",
        "-r",
        "20",
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-crf",
        "27",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        "-an",
        str(dst),
    ]
    subprocess.run(cmd, check=True)


def extract_demo_goals() -> dict[str, Any]:
    goals_dir = OUT_ROOT / "goals"
    goals_dir.mkdir(parents=True, exist_ok=True)

    with h5py.File(DEMO_H5, "r") as hf:
        lg = hf["state/left_ee_joint_states"][:, 0].astype(np.float32)
        rg = hf["state/right_ee_joint_states"][:, 0].astype(np.float32)
        lp = hf["state/left_ee_poses"][:, :3].astype(np.float32)
        rp = hf["state/right_ee_poses"][:, :3].astype(np.float32)
        raw_jpegs = hf["vision/cam_head/colors"][:]

    sched = extract_episode_schedule(lg, rg, lp, rp)
    T = int(sched.num_frames)

    # Compute normalized EE speed for timeline chart
    l_spd = np.linalg.norm(np.diff(lp, axis=0, prepend=lp[:1]), axis=1)
    r_spd = np.linalg.norm(np.diff(rp, axis=0, prepend=rp[:1]), axis=1)
    spd = (l_spd + r_spd)
    spd_norm = (spd / max(float(np.percentile(spd, 98)), 1e-6)).clip(0.0, 1.2)

    # Pick 10 anchor timesteps spanning all 3 transfers & button presses
    anchors = sorted({int(round(p * (T - 1))) for p in [0.02, 0.11, 0.21, 0.32, 0.44, 0.56, 0.67, 0.78, 0.88, 0.95]})

    needed_frames: set[int] = set()
    anchor_records = []
    modes = {
        "exp11_half": "fixed_half",
        "exp12_chunk": "fixed_chunk",
        "exp13_kf": "kinematic_kf",
        "exp14_subtask": "semantic_subtask",
        "exp15_dual": "dual_scale",
    }

    for t in anchors:
        needed_frames.add(t)
        rec: dict[str, Any] = {"t": t, "pi05": {}, "openwam": {}}
        for exp_tag, gm in modes.items():
            pi_idxs = resolve_goal_indices(t, sched, gm, chunk_horizon=50, advance_delta=5)
            ow_idxs = resolve_goal_indices(t, sched, gm, chunk_horizon=32, advance_delta=5)
            rec["pi05"][exp_tag] = [int(i) for i in pi_idxs]
            rec["openwam"][exp_tag] = [int(i) for i in ow_idxs]
            needed_frames.update(int(i) for i in pi_idxs)
            needed_frames.update(int(i) for i in ow_idxs)
        anchor_records.append(rec)

    for f_idx in tqdm(sorted(needed_frames), desc="Exporting demo goal JPEGs"):
        buf = np.frombuffer(bytes(raw_jpegs[f_idx]), dtype=np.uint8)
        bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        crop = bgr[100:460, 80:560]  # 480x360 workspace crop
        small = cv2.resize(crop, (384, 288), interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(goals_dir / f"f_{f_idx:04d}.jpg"), small, [int(cv2.IMWRITE_JPEG_QUALITY), 86])

    # Downsample curves every 3 steps for lightweight SVG rendering
    step_ds = 3
    return {
        "T": T,
        "keyframes": [int(x) for x in sched.kinematic_keyframes],
        "subtasks": [int(x) for x in sched.semantic_subtasks],
        "curve_t": list(range(0, T, step_ds)),
        "left_grip": [round(float(lg[i]), 3) for i in range(0, T, step_ds)],
        "right_grip": [round(float(rg[i]), 3) for i in range(0, T, step_ds)],
        "ee_speed": [round(float(spd_norm[i]), 3) for i in range(0, T, step_ds)],
        "anchors": anchor_records,
    }


def main() -> None:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    vid_dir = OUT_ROOT / "videos"
    vid_dir.mkdir(parents=True, exist_ok=True)

    rows = json.loads(METRICS_JSON.read_text(encoding="utf-8"))
    by_key = {(r["arch"], r["exp_tag"]): r for r in rows}

    # Scan candidate episodes per model to pick representative rollouts
    # Prefer a shared episode ID where OpenWAM exp12_chunk & exp11_half succeed AND Pi_05 exp14_subtask transfers >=2 blocks!
    ep_maps: dict[tuple[str, str], dict[int, Path]] = {}
    for (arch, exp_tag), r in by_key.items():
        edir = Path(r["eval_dir"])
        ep_maps[(arch, exp_tag)] = {ep_num(p): p for p in edir.glob("episode_*_cam_head_*.mp4")}

    ow12_succ = {eid for eid, p in ep_maps[("openwam", "exp12_chunk")].items() if "_succ" in p.name}
    ow11_succ = {eid for eid, p in ep_maps[("openwam", "exp11_half")].items() if "_succ" in p.name}
    ow13_succ = {eid for eid, p in ep_maps[("openwam", "exp13_kf")].items() if "_succ" in p.name}

    shared_cands = sorted(ow12_succ & ow11_succ & ow13_succ) or sorted(ow12_succ & ow11_succ) or sorted(ow12_succ)
    chosen_shared_ep = shared_cands[0] if shared_cands else 0
    best_pi14_score = -1
    for eid in shared_cands[:15]:
        p14 = ep_maps[("pi05", "exp14_subtask")].get(eid)
        if p14 is not None:
            info = inspect_episode_mp4(p14)
            if info["max_stage"] > best_pi14_score:
                best_pi14_score = info["max_stage"]
                chosen_shared_ep = eid

    print(f"[INFO] Selected matched comparison layout episode_{chosen_shared_ep:07d} (Pi_05 exp14 transfers={best_pi14_score})")

    video_meta: dict[str, Any] = {}
    all_pairs = [(arch, exp_tag) for arch in ("pi05", "openwam") for exp_tag in EXPS]
    for arch, exp_tag in tqdm(all_pairs, desc="Compressing 12 rollout MP4s"):
        emap = ep_maps[(arch, exp_tag)]
        # Use matched layout episode if representative; for models whose headline behavior is success (e.g. exp14/15 openwam if >0%) or if missing, fall back cleanly
        src = emap.get(chosen_shared_ep)
        used_ep = chosen_shared_ep
        if src is None:
            used_ep = sorted(emap.keys())[0]
            src = emap[used_ep]
        # For Pi_05 exp14_subtask, if matched ep happened to be 0 transfers, pick best >=2 transfer ep so user can see its multi-stage behavior clearly while noting episode ID!
        info = inspect_episode_mp4(src)
        if arch == "pi05" and exp_tag in ("exp14_subtask", "exp01_none") and info["max_stage"] == 0:
            for alt_eid, alt_p in sorted(emap.items())[:25]:
                alt_info = inspect_episode_mp4(alt_p)
                if alt_info["max_stage"] >= 2:
                    src, used_ep, info = alt_p, alt_eid, alt_info
                    break

        out_name = f"{arch}_{exp_tag}.mp4"
        if not (vid_dir / out_name).is_file():
            compress_mp4(src, vid_dir / out_name)
        size_kb = round((vid_dir / out_name).stat().st_size / 1024.0, 1)
        video_meta[f"{arch}_{exp_tag}"] = {
            "file": f"./assets/videos/{out_name}",
            "episode_id": used_ep,
            "size_kb": size_kb,
            **info,
        }

    demo_goals = extract_demo_goals()
    manifest = {
        "matched_episode_id": chosen_shared_ep,
        "metrics": rows,
        "videos": video_meta,
        "demo": demo_goals,
    }
    (OUT_ROOT / "media_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[OK] Exported site media & manifest to {OUT_ROOT}")


if __name__ == "__main__":
    main()
