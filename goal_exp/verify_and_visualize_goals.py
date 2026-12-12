"""Verify Stage 1 Goal Extraction across all 50 swap_blocks episodes and render a visual check figure."""

from __future__ import annotations

import json
from pathlib import Path

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from stage1_goals import decode_jpeg_bytes, extract_episode_schedule, resolve_goal_indices


def main():
    data_dir = Path("/data/yxl/datasets/RoboDojo/data/RoboDojo/swap_blocks/arx_x5/data")
    ep_files = sorted(data_dir.glob("episode_*.hdf5"))[:50]
    print(f"Found {len(ep_files)} episodes in {data_dir}")

    kf_counts = []
    sub_counts = []
    lengths = []
    schedules_dump = {}

    for ep_path in ep_files:
        with h5py.File(ep_path, "r") as f:
            lg = f["state/left_ee_joint_states"][:, 0]
            rg = f["state/right_ee_joint_states"][:, 0]
            lp = f["state/left_ee_poses"][:, :3]
            rp = f["state/right_ee_poses"][:, :3]
            sched = extract_episode_schedule(lg, rg, lp, rp)
            kf_counts.append(len(sched.kinematic_keyframes))
            sub_counts.append(len(sched.semantic_subtasks))
            lengths.append(sched.num_frames)
            schedules_dump[ep_path.name] = {
                "num_frames": sched.num_frames,
                "kinematic_keyframes": sched.kinematic_keyframes,
                "semantic_subtasks": sched.semantic_subtasks,
            }

    out_json = Path("/data/yxl/datasets/RoboDojo/data/RoboDojo/swap_blocks/arx_x5/stage1_schedules.json")
    out_json.write_text(json.dumps(schedules_dump, indent=2))
    print(f"Saved schedules to {out_json}")
    print(
        f"Summary over {len(ep_files)} episodes:\n"
        f"  Length (steps): min={min(lengths)}, mean={np.mean(lengths):.1f}, max={max(lengths)}\n"
        f"  Exp 1.3 Kinematic Keyframes count: min={min(kf_counts)}, mean={np.mean(kf_counts):.2f}, max={max(kf_counts)}\n"
        f"  Exp 1.4 Semantic Subtasks count:   min={min(sub_counts)}, mean={np.mean(sub_counts):.2f}, max={max(sub_counts)}"
    )
    print("  Sample ep_0000000 KFs:     ", schedules_dump["episode_0000000.hdf5"]["kinematic_keyframes"])
    print("  Sample ep_0000000 Subtasks:", schedules_dump["episode_0000000.hdf5"]["semantic_subtasks"])

    # Render visualization on episode_0000000 at 4 representative query steps t
    ep0 = ep_files[0]
    with h5py.File(ep0, "r") as f:
        lg = f["state/left_ee_joint_states"][:, 0]
        rg = f["state/right_ee_joint_states"][:, 0]
        lp = f["state/left_ee_poses"][:, :3]
        rp = f["state/right_ee_poses"][:, :3]
        sched0 = extract_episode_schedule(lg, rg, lp, rp)
        raw_head = f["vision/cam_head/colors"][:]

    query_steps = [10, 66, 155, 305]  # Early pick, right before place-1 (tests anti-stall delta!), mid-task, final transfer
    cols = [
        ("Current Obs (t)", None),
        ("Exp 1.1: t+H/2 (H=32)", "fixed_half"),
        ("Exp 1.2: t+H (H=32)", "fixed_chunk"),
        ("Exp 1.3: Kinematic KF", "kinematic_kf"),
        ("Exp 1.4: Subtask End", "semantic_subtask"),
    ]

    fig, axes = plt.subplots(len(query_steps), len(cols), figsize=(18, 11.5), dpi=130)
    fig.suptitle(
        f"Stage 1 Goal Horizons on swap_blocks (episode_0000000, T={sched0.num_frames})\n"
        f"Exp 1.3 KFs={sched0.kinematic_keyframes} | Exp 1.4 Subtasks={sched0.semantic_subtasks}",
        fontsize=12,
        fontweight="bold",
    )

    for r, t in enumerate(query_steps):
        for c, (title, mode) in enumerate(cols):
            ax = axes[r, c]
            if mode is None:
                idx = t
                label = f"t = {t}"
            else:
                idx = resolve_goal_indices(t, sched0, mode, chunk_horizon=32, advance_delta=5)[0]
                label = f"Goal frame = {idx} (+{idx - t} steps)"
            img = decode_jpeg_bytes(raw_head[idx])
            ax.imshow(img)
            if r == 0:
                ax.set_title(title, fontsize=10.5, fontweight="bold")
            ax.set_xlabel(label, fontsize=9.5)
            ax.set_xticks([])
            ax.set_yticks([])

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    vis_path = Path("/data/yxl/logs/stage1_swap_blocks_goals_vis.png")
    fig.savefig(vis_path)
    print(f"Saved visual check chart to {vis_path}")


if __name__ == "__main__":
    main()
