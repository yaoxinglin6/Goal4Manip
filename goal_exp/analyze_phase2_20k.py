#!/usr/bin/env python3
"""Phase 2 20,000-Step 10-Task Co-Training & Closed-Loop Multi-Task Analyzer.

Aggregates all 12 `20,000`-step 10-task co-trained models (`Pi_05` VLA & `OpenWAM` WAM x 6 Temporal Horizons)
and all 120 closed-loop simulation evaluations (`12 models x 10 tasks x 20 unseen layouts = 2,400 episodes`),
compares against the earlier short-step Phase 2 run (`Pi_05` 6k / `OpenWAM` 1.2k) and Phase 1 single-task
`swap_blocks` pilot, and renders three publication-grade figures under `/data/yxl/logs/phase2_20k/report_assets/`:
  1. `phase2_20k_convergence_curves.png` : Full 0->20,000-step loss convergence trajectories across 6 horizons.
  2. `phase2_20k_multitask_overview.png` : 2x2 overview (20k 10-Task SR, Short-Step->20k Scaling Gain,
                                           20k 10-Task Official Score, and 20k Loss vs Closed-Loop SR alignment).
  3. `phase2_20k_10task_heatmap.png`     : Side-by-side 10-Task x 6-Horizon annotated SR (%) heatmaps (VLA vs WAM).
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

EVAL_ROOT = Path("/data/yxl/eval_result/RoboDojo")
TRAIN_20K_LOG_DIR = Path("/data/yxl/logs/phase2_20k/train")
SHORT_METRICS_JSON = Path("/data/yxl/logs/phase2_eval/report_assets/phase2_complete_metrics.json")
SHORT_SUMMARY_JSON = Path("/data/yxl/logs/phase2_eval/phase2_summary.json")
P1_METRICS_JSON = Path("/data/yxl/logs/stage1_eval/report_assets/stage1_complete_metrics.json")
OUT_DIR = Path("/data/yxl/logs/phase2_20k/report_assets")

TASKS_10 = [
    ("organize_table", "T01 Organize Table"),
    ("swap_blocks", "T02 Swap Blocks"),
    ("play_stacking_toy", "T03 Stacking Toy"),
    ("fill_egg_holder", "T04 Fill Egg Holder"),
    ("classify_objects", "T05 Classify Objects"),
    ("fill_pen_holder", "T06 Fill Pen Holder"),
    ("put_bottles_into_dustbin", "T07 Bottles->Dustbin"),
    ("pack_objects_into_box", "T08 Pack Into Box"),
    ("sort_nesting_dolls_by_size", "T09 Nesting Dolls"),
    ("play_tic_tac_toe", "T10 Tic-Tac-Toe"),
]

EXPERIMENTS = [
    ("exp01_none", "Exp 0.1\nNone", "Exp 0.1 (No Goal)", "#64748b"),
    ("exp11_half", "Exp 1.1\nt+H/2", "Exp 1.1 (Fixed t+H/2)", "#0284c7"),
    ("exp12_chunk", "Exp 1.2\nt+H", "Exp 1.2 (Fixed t+H)", "#ea580c"),
    ("exp13_kf", "Exp 1.3\nKin. KF", "Exp 1.3 (Kinematic KF)", "#9333ea"),
    ("exp14_subtask", "Exp 1.4\nSubtask", "Exp 1.4 (Semantic Subtask)", "#16a34a"),
    ("exp15_dual", "Exp 1.5\nDual", "Exp 1.5 (Dual-Scale)", "#dc2626"),
]


def find_task_result(arch: str, ckpt_prefix: str, exp_tag: str, task_name: str) -> dict[str, Any] | None:
    policy_name = "Pi_05" if arch == "pi05" else "OpenWAM"
    action = "joint" if arch == "pi05" else "ee"
    ckpt_name = f"RoboDojo-{ckpt_prefix}_{exp_tag}-arx_x5-{action}-0"
    parent = EVAL_ROOT / task_name / policy_name / "arx_x5" / f"0_ckpt_name={ckpt_name},action_type={action}"
    if not parent.exists():
        return None
    best: tuple[int, str, dict[str, Any]] | None = None
    for rj in sorted(parent.glob("*/_result.json")):
        try:
            d = json.loads(rj.read_text(encoding="utf-8"))
            if "success_rate" not in d:
                continue
            n_eps = max(int(d.get("eval_time", 0)), len(d.get("details", {})) + int(d.get("unstable_nums", 0)))
            if n_eps == 0:
                continue
            cand = (
                n_eps,
                rj.parent.name,
                {
                    "sr_pct": round(100.0 * float(d.get("success_rate", 0.0)), 2),
                    "score": round(float(d.get("score", 0.0)), 2),
                    "num_episodes": n_eps,
                    "result_json": str(rj),
                },
            )
            if best is None or (cand[0], cand[1]) >= (best[0], best[1]):
                best = cand
        except Exception:
            continue
    return best[2] if best is not None else None


def parse_20k_train_curves() -> tuple[dict[str, dict[str, Any]], dict[str, list[tuple[int, float]]], dict[str, list[tuple[int, float, float]]]]:
    summary: dict[str, dict[str, Any]] = {}
    pi_curves: dict[str, list[tuple[int, float]]] = {}
    wam_curves: dict[str, list[tuple[int, float, float]]] = {}

    for exp_tag, _, _, _ in EXPERIMENTS:
        p_log = TRAIN_20K_LOG_DIR / f"p2_20k_pi05_{exp_tag}.log"
        if p_log.is_file():
            txt = p_log.read_text(errors="ignore").split("=== Launching")[-1].replace("\r", "\n")
            ms = re.findall(r"Step\s+(\d+):[^\n]*?loss=([0-9.]+)", txt)
            by_s = {int(s): float(v) for s, v in ms}
            if by_s:
                pts = sorted(by_s.items())
                pi_curves[exp_tag] = pts
                tail = [v for _, v in pts[-10:]]
                at_6k = [v for s, v in pts if 5500 <= s <= 6000]
                summary[f"pi05_{exp_tag}"] = {
                    "last_step": pts[-1][0],
                    "final_loss": round(pts[-1][1], 5),
                    "smoothed_20k_loss": round(float(np.mean(tail)), 5),
                    "loss_at_6k": round(float(np.mean(at_6k)), 5) if at_6k else None,
                }

        w_log = TRAIN_20K_LOG_DIR / f"p2_20k_openwam_{exp_tag}.log"
        if w_log.is_file():
            txt = w_log.read_text(errors="ignore").split("=== Launching")[-1].replace("\r", "\n")
            ms = re.findall(
                r"(\d+)/20000\s+\[[^\]]+\s+loss=([0-9.]+),\s*video=([0-9.]+),\s*action=([0-9.]+)",
                txt,
            )
            by_s_w = {int(s): (float(l), float(v), float(a)) for s, l, v, a in ms}
            if by_s_w:
                keys = sorted(by_s_w)
                # Downsample every ~100 steps for compact curve plotting
                curve_pts: list[tuple[int, float, float]] = []
                bucket_sz = 200
                for b_lo in range(0, max(keys) + 1, bucket_sz):
                    sub = [by_s_w[k] for k in keys if b_lo <= k < b_lo + bucket_sz]
                    if sub:
                        curve_pts.append(
                            (
                                b_lo + bucket_sz // 2,
                                float(np.mean([x[1] for x in sub])),
                                float(np.mean([x[2] for x in sub])),
                            )
                        )
                wam_curves[exp_tag] = curve_pts
                max_s = keys[-1]
                tail_w = [by_s_w[k] for k in keys if k >= max(1, max_s - 300)]
                early_w = [by_s_w[k] for k in keys if 250 <= k <= 400]
                summary[f"openwam_{exp_tag}"] = {
                    "last_step": max_s,
                    "smoothed_total": round(float(np.mean([x[0] for x in tail_w])), 5),
                    "smoothed_video": round(float(np.mean([x[1] for x in tail_w])), 5),
                    "smoothed_action": round(float(np.mean([x[2] for x in tail_w])), 5),
                    "early_300step_action": round(float(np.mean([x[2] for x in early_w])), 5) if early_w else None,
                }

    return summary, pi_curves, wam_curves


def plot_convergence_curves(
    pi_curves: dict[str, list[tuple[int, float]]],
    wam_curves: dict[str, list[tuple[int, float, float]]],
) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(18.0, 5.4), dpi=220)
    plt.subplots_adjust(wspace=0.25, top=0.84, bottom=0.14)

    # Panel A: Pi_05 Action Flow Loss (0 -> 20,000)
    ax = axes[0]
    for tag, _, full_lbl, col in EXPERIMENTS:
        pts = pi_curves.get(tag, [])
        if pts:
            xs = [p[0] for p in pts if p[0] >= 100]
            ys = [p[1] for p in pts if p[0] >= 100]
            ax.plot(xs, ys, linewidth=1.9, label=full_lbl, color=col, alpha=0.92)
    ax.axvline(6000, color="#0f172a", linestyle="--", linewidth=1.4, label="Prev. 6k Cutoff")
    ax.set_xlabel("Optimizer Steps", fontsize=10, fontweight="bold")
    ax.set_ylabel("Action Flow-Matching Loss (Log Scale)", fontsize=10, fontweight="bold")
    ax.set_yscale("log")
    ax.set_title("(A) Pi_05 (VLA) 10-Task Action Loss (0 -> 20k)", fontsize=11, fontweight="bold")
    ax.grid(True, which="both", linestyle="--", alpha=0.35)
    ax.legend(loc="upper right", fontsize=7.6, frameon=True)

    # Panel B: OpenWAM Action Flow Loss (0 -> 20,000)
    ax = axes[1]
    for tag, _, full_lbl, col in EXPERIMENTS:
        pts_w = wam_curves.get(tag, [])
        if pts_w:
            xs = [p[0] for p in pts_w if p[0] >= 200]
            ys = [p[2] for p in pts_w if p[0] >= 200]
            ax.plot(xs, ys, linewidth=1.9, label=full_lbl, color=col, alpha=0.92)
    ax.axvline(300, color="#0f172a", linestyle="--", linewidth=1.4, label="Prev. Short Cutoff (~300 opt)")
    ax.set_xlabel("Optimizer Steps", fontsize=10, fontweight="bold")
    ax.set_ylabel("Action Flow-Matching Loss (Log Scale)", fontsize=10, fontweight="bold")
    ax.set_yscale("log")
    ax.set_title("(B) OpenWAM (WAM) 10-Task Action Loss (0 -> 20k)", fontsize=11, fontweight="bold")
    ax.grid(True, which="both", linestyle="--", alpha=0.35)
    ax.legend(loc="upper right", fontsize=7.6, frameon=True)

    # Panel C: OpenWAM Video Flow Loss (0 -> 20,000)
    ax = axes[2]
    for tag, _, full_lbl, col in EXPERIMENTS:
        pts_w = wam_curves.get(tag, [])
        if pts_w:
            xs = [p[0] for p in pts_w if p[0] >= 200]
            ys = [p[1] for p in pts_w if p[0] >= 200]
            ax.plot(xs, ys, linewidth=1.9, label=full_lbl, color=col, alpha=0.92)
    ax.set_xlabel("Optimizer Steps", fontsize=10, fontweight="bold")
    ax.set_ylabel("Video World-Model Flow Loss", fontsize=10, fontweight="bold")
    ax.set_title("(C) OpenWAM (WAM) 10-Task Video Flow Loss (0 -> 20k)", fontsize=11, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="upper right", fontsize=7.6, frameon=True)

    fig.suptitle(
        "Phase 2 10-Task Co-Training Convergence Scaling (20,000 Optimizer Steps Across All 6 Temporal Horizons)",
        fontsize=13.0,
        fontweight="bold",
        y=0.96,
    )
    fig.savefig(OUT_DIR / "phase2_20k_convergence_curves.png", bbox_inches="tight")
    plt.close(fig)


def plot_overview_and_heatmap(
    rows_20k: list[dict[str, Any]],
    rows_short: dict[tuple[str, str], dict[str, Any]],
    train_summary: dict[str, dict[str, Any]],
) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    by_key = {(r["arch"], r["exp_tag"]): r for r in rows_20k}
    x = np.arange(len(EXPERIMENTS))
    x_labels = [s for _, s, _, _ in EXPERIMENTS]

    # Figure 2: 2x2 Multi-Task Overview & Scaling Jump
    fig, axes = plt.subplots(2, 2, figsize=(16.0, 10.6), dpi=220)
    plt.subplots_adjust(wspace=0.25, hspace=0.34, top=0.91, bottom=0.08)
    w = 0.36

    # Panel A: 20k 10-Task Macro-Average SR (%)
    ax = axes[0, 0]
    pi_sr = [float(by_key.get(("pi05", t), {}).get("mean_sr_pct") or 0.0) for t, _, _, _ in EXPERIMENTS]
    ow_sr = [float(by_key.get(("openwam", t), {}).get("mean_sr_pct") or 0.0) for t, _, _, _ in EXPERIMENTS]
    b1 = ax.bar(x - w / 2, pi_sr, w, label="Pi_05 (VLA, 20k Steps)", color="#2563eb", edgecolor="#1e3a8a", linewidth=0.8)
    b2 = ax.bar(x + w / 2, ow_sr, w, label="OpenWAM (WAM, 20k Steps)", color="#ea580c", edgecolor="#7c2d12", linewidth=0.8)
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                h + 0.7,
                f"{h:.1f}%",
                ha="center",
                va="bottom",
                fontsize=7.6,
                fontweight="bold",
            )
    ax.set_xticks(x)
    ax.set_xticklabels(x_labels, fontsize=8.8)
    ax.set_ylabel("10-Task Mean Success Rate (%)", fontsize=10, fontweight="bold")
    ax.set_title("(A) 20,000-Step 10-Task Closed-Loop Success Rate", fontsize=11, fontweight="bold")
    ax.set_ylim(0, max(max(pi_sr + ow_sr, default=40.0) * 1.25, 35.0))
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper left", fontsize=8.5, frameon=True)

    # Panel B: Short-Step vs 20,000-Step Scaling Gain
    ax = axes[0, 1]
    pi_short = [float(rows_short.get(("pi05", t), {}).get("mean_sr_pct") or 0.0) for t, _, _, _ in EXPERIMENTS]
    ow_short = [float(rows_short.get(("openwam", t), {}).get("mean_sr_pct") or 0.0) for t, _, _, _ in EXPERIMENTS]
    ax.plot(x, pi_short, "o--", color="#93c5fd", linewidth=1.8, label="Pi_05 Short-Step (6k)")
    ax.plot(x, pi_sr, "o-", color="#1d4ed8", linewidth=2.4, label="Pi_05 Converged (20k)")
    ax.plot(x, ow_short, "s--", color="#fdba74", linewidth=1.8, label="OpenWAM Short-Step (1.2k)")
    ax.plot(x, ow_sr, "D-", color="#c2410c", linewidth=2.4, label="OpenWAM Converged (20k)")
    ax.set_xticks(x)
    ax.set_xticklabels(x_labels, fontsize=8.8)
    ax.set_ylabel("10-Task Mean Success Rate (%)", fontsize=10, fontweight="bold")
    ax.set_title("(B) Scaling Gain: Under-Converged Short Run vs 20k Steps", fontsize=11, fontweight="bold")
    ax.set_ylim(0, max(max(pi_sr + ow_sr + pi_short, default=40.0) * 1.25, 35.0))
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="upper left", fontsize=8.2, frameon=True)

    # Panel C: 20k 10-Task Macro-Average Official Score (/ 100)
    ax = axes[1, 0]
    pi_sc = [float(by_key.get(("pi05", t), {}).get("mean_score") or 0.0) for t, _, _, _ in EXPERIMENTS]
    ow_sc = [float(by_key.get(("openwam", t), {}).get("mean_score") or 0.0) for t, _, _, _ in EXPERIMENTS]
    b1 = ax.bar(x - w / 2, pi_sc, w, label="Pi_05 (VLA, 20k Steps)", color="#2563eb", edgecolor="#1e3a8a", linewidth=0.8)
    b2 = ax.bar(x + w / 2, ow_sc, w, label="OpenWAM (WAM, 20k Steps)", color="#ea580c", edgecolor="#7c2d12", linewidth=0.8)
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                h + 0.7,
                f"{h:.1f}",
                ha="center",
                va="bottom",
                fontsize=7.6,
                fontweight="bold",
            )
    ax.set_xticks(x)
    ax.set_xticklabels(x_labels, fontsize=8.8)
    ax.set_ylabel("10-Task Mean RoboDojo Score (/ 100)", fontsize=10, fontweight="bold")
    ax.set_title("(C) 20,000-Step 10-Task Official Benchmark Score", fontsize=11, fontweight="bold")
    ax.set_ylim(0, max(max(pi_sc + ow_sc, default=40.0) * 1.25, 40.0))
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper left", fontsize=8.5, frameon=True)

    # Panel D: 20k Converged Flow-Matching Losses Across Horizons
    ax = axes[1, 1]
    ax2 = ax.twinx()
    pi_l = [train_summary.get(f"pi05_{t}", {}).get("smoothed_20k_loss", np.nan) for t, _, _, _ in EXPERIMENTS]
    ow_al = [train_summary.get(f"openwam_{t}", {}).get("smoothed_action", np.nan) for t, _, _, _ in EXPERIMENTS]
    ow_vl = [train_summary.get(f"openwam_{t}", {}).get("smoothed_video", np.nan) for t, _, _, _ in EXPERIMENTS]
    l1 = ax.plot(x, pi_l, "o-", color="#2563eb", linewidth=2.2, label="Pi_05 Action Loss @ 20k")
    l2 = ax.plot(x, ow_al, "D-", color="#ea580c", linewidth=2.2, label="OpenWAM Action Loss @ 20k")
    l3 = ax2.plot(x, ow_vl, "s--", color="#16a34a", linewidth=2.0, label="OpenWAM Video Loss @ 20k (right)")
    ax.set_xticks(x)
    ax.set_xticklabels(x_labels, fontsize=8.8)
    ax.set_ylabel("Converged Action Flow Loss (20k)", fontsize=10, fontweight="bold")
    ax2.set_ylabel("Converged Video Flow Loss (20k)", fontsize=10, fontweight="bold", color="#15803d")
    ax.set_title("(D) 20,000-Step Converged Loss Sensitivity to Horizon", fontsize=11, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.35)
    lns = l1 + l2 + l3
    ax.legend(lns, [l.get_label() for l in lns], loc="upper right", fontsize=8.0, frameon=True)

    fig.suptitle(
        "Phase 2 (20,000 Steps): 10-Task RoboDojo Co-Training & Temporal Horizon Study (Pi_05 VLA vs OpenWAM WAM)",
        fontsize=13.2,
        fontweight="bold",
        y=0.965,
    )
    fig.savefig(OUT_DIR / "phase2_20k_multitask_overview.png", bbox_inches="tight")
    plt.close(fig)

    # Figure 3: Side-by-Side 10-Task x 6-Horizon Heatmaps
    fig, axes = plt.subplots(1, 2, figsize=(16.4, 7.0), dpi=220)
    plt.subplots_adjust(wspace=0.28, top=0.86, bottom=0.14)

    for idx_a, (arch, title_a, cmap_name) in enumerate(
        [
            ("pi05", "Pi_05 (VLA, 20k Steps, Joint, H=50, Replan=20)", "Blues"),
            ("openwam", "OpenWAM (WAM, 20k Steps, EE, H=32, Replan=16)", "Oranges"),
        ]
    ):
        ax = axes[idx_a]
        mat = np.full((len(TASKS_10), len(EXPERIMENTS)), np.nan)
        for r_i, (t_key, _) in enumerate(TASKS_10):
            for c_i, (e_tag, _, _, _) in enumerate(EXPERIMENTS):
                t_dict = by_key.get((arch, e_tag), {}).get("tasks", {}).get(t_key)
                if t_dict is not None:
                    mat[r_i, c_i] = float(t_dict["sr_pct"])
        vmax = max(float(np.nanmax(mat)) if not np.all(np.isnan(mat)) else 50.0, 50.0)
        im = ax.imshow(np.nan_to_num(mat, nan=0.0), cmap=cmap_name, vmin=0.0, vmax=vmax, aspect="auto")
        for r_i in range(len(TASKS_10)):
            for c_i in range(len(EXPERIMENTS)):
                val = mat[r_i, c_i]
                txt = "—" if np.isnan(val) else f"{val:.0f}%"
                color = "white" if (not np.isnan(val) and val > 0.55 * vmax) else "#0f172a"
                ax.text(c_i, r_i, txt, ha="center", va="center", fontsize=8.3, fontweight="bold", color=color)
        ax.set_xticks(np.arange(len(EXPERIMENTS)))
        ax.set_xticklabels(x_labels, fontsize=8.5)
        ax.set_yticks(np.arange(len(TASKS_10)))
        ax.set_yticklabels([lbl for _, lbl in TASKS_10], fontsize=8.8)
        ax.set_title(title_a, fontsize=11.2, fontweight="bold")
        fig.colorbar(im, ax=ax, fraction=0.042, pad=0.03, label="Success Rate (%)")

    fig.suptitle(
        "Per-Task Closed-Loop Success Rate (%) at 20,000 Steps Across All 10 RoboDojo Tasks (20 Unseen Layouts / Cell)",
        fontsize=13.0,
        fontweight="bold",
        y=0.96,
    )
    fig.savefig(OUT_DIR / "phase2_20k_10task_heatmap.png", bbox_inches="tight")
    plt.close(fig)


def collect_short_step_rows() -> dict[tuple[str, str], dict[str, Any]]:
    out: dict[tuple[str, str], dict[str, Any]] = {}
    for arch in ("pi05", "openwam"):
        for exp_tag, _, _, _ in EXPERIMENTS:
            t_map: dict[str, Any] = {}
            for t_key, _ in TASKS_10:
                res = find_task_result(arch, "cotrain10", exp_tag, t_key)
                if res is not None:
                    t_map[t_key] = res
            srs = [v["sr_pct"] for v in t_map.values()]
            scs = [v["score"] for v in t_map.values()]
            out[(arch, exp_tag)] = {
                "completed_tasks": len(t_map),
                "mean_sr_pct": round(float(np.mean(srs)), 2) if srs else 0.0,
                "mean_score": round(float(np.mean(scs)), 2) if scs else 0.0,
                "tasks": t_map,
            }
    return out


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    train_summary, pi_curves, wam_curves = parse_20k_train_curves()
    rows_short = collect_short_step_rows()
    rows_20k: list[dict[str, Any]] = []

    for arch in ("pi05", "openwam"):
        for exp_tag, _, full_label, _ in EXPERIMENTS:
            tasks_map: dict[str, Any] = {}
            for t_key, _ in TASKS_10:
                res = find_task_result(arch, "cotrain10_20k", exp_tag, t_key)
                if res is not None:
                    tasks_map[t_key] = res
            srs = [v["sr_pct"] for v in tasks_map.values()]
            scs = [v["score"] for v in tasks_map.values()]
            short_entry = rows_short.get((arch, exp_tag), {})
            row = {
                "arch": arch,
                "exp_tag": exp_tag,
                "label": full_label,
                "completed_tasks": len(tasks_map),
                "mean_sr_pct": round(float(np.mean(srs)), 2) if srs else None,
                "mean_score": round(float(np.mean(scs)), 2) if scs else None,
                "short_step_mean_sr_pct": short_entry.get("mean_sr_pct"),
                "short_step_mean_score": short_entry.get("mean_score"),
                "train_20k_loss": train_summary.get(f"{arch}_{exp_tag}", {}),
                "tasks": tasks_map,
            }
            rows_20k.append(row)
            print(
                f"[{arch.upper():7s} | {exp_tag:13s}] Tasks={len(tasks_map):2d}/10 | "
                f"20k_SR={str(row['mean_sr_pct']):>6s}% (Short={str(row['short_step_mean_sr_pct']):>5s}%) | "
                f"20k_Score={str(row['mean_score']):>6s} | Loss={row['train_20k_loss']}",
                flush=True,
            )

    payload = {
        "models_20k": rows_20k,
        "train_20k_summary": train_summary,
    }
    out_json = OUT_DIR / "phase2_20k_complete_metrics.json"
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    plot_convergence_curves(pi_curves, wam_curves)
    plot_overview_and_heatmap(rows_20k, rows_short, train_summary)
    print(f"[OK] Saved {out_json} and all 3 Phase 2 20k figures under {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
