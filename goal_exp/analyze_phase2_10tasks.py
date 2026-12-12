#!/usr/bin/env python3
"""Comprehensive Phase 2 10-Task Co-Training & Multi-Task Evaluation Analyzer.

Aggregates closed-loop evaluation results across all 12 Phase 2 models (Pi_05 & OpenWAM x 6 Goal Horizons)
and all 10 RoboDojo tasks (20 unseen layouts/task = 2,400 closed-loop episodes total), parses 10-task
co-training flow-matching losses, and generates publication-grade figures:
  1. `phase2_multitask_overview.png`: 2x2 overview (10-Task Mean SR, 10-Task Mean Score,
     Single-Task vs Co-Trained `swap_blocks` comparison, and 10-Task Training Loss alignment).
  2. `phase2_10task_heatmap.png`: Side-by-side 10-Task x 6-Horizon annotated SR (%) heatmaps for VLA vs WAM.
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
P2_TRAIN_LOG_DIR = Path("/data/yxl/logs/phase2_train")
P1_METRICS_JSON = Path("/data/yxl/logs/stage1_eval/report_assets/stage1_complete_metrics.json")
OUT_DIR = Path("/data/yxl/logs/phase2_eval/report_assets")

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
    ("exp01_none", "Exp 0.1\nNone", "Exp 0.1 (No Goal)"),
    ("exp11_half", "Exp 1.1\nt+H/2", "Exp 1.1 (Fixed t+H/2)"),
    ("exp12_chunk", "Exp 1.2\nt+H", "Exp 1.2 (Fixed t+H)"),
    ("exp13_kf", "Exp 1.3\nKin. KF", "Exp 1.3 (Kinematic KF)"),
    ("exp14_subtask", "Exp 1.4\nSubtask", "Exp 1.4 (Semantic Subtask)"),
    ("exp15_dual", "Exp 1.5\nDual", "Exp 1.5 (Dual-Scale)"),
]


def find_task_result(arch: str, exp_tag: str, task_name: str) -> dict[str, Any] | None:
    policy_name = "Pi_05" if arch == "pi05" else "OpenWAM"
    action = "joint" if arch == "pi05" else "ee"
    ckpt_name = f"RoboDojo-cotrain10_{exp_tag}-arx_x5-{action}-0"
    parent = EVAL_ROOT / task_name / policy_name / "arx_x5" / f"0_ckpt_name={ckpt_name},action_type={action}"
    if not parent.exists():
        return None
    best: tuple[int, str, dict[str, Any]] | None = None
    for rj in sorted(parent.glob("*/_result.json")):
        try:
            d = json.loads(rj.read_text(encoding="utf-8"))
            if "success_rate" not in d:
                continue
            n_eps = max(int(d.get("eval_time", 0)), len(d.get("details", {})))
            if n_eps == 0:
                continue
            cand = (n_eps, rj.parent.name, {
                "sr_pct": round(100.0 * float(d.get("success_rate", 0.0)), 2),
                "score": round(float(d.get("score", 0.0)), 2),
                "num_episodes": n_eps,
                "result_json": str(rj),
            })
            if best is None or (cand[0], cand[1]) >= (best[0], best[1]):
                best = cand
        except Exception:
            continue
    return best[2] if best is not None else None


def parse_phase2_train_losses() -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for exp_tag, _, _ in EXPERIMENTS:
        p_log = P2_TRAIN_LOG_DIR / f"p2_pi05_{exp_tag}.log"
        if p_log.is_file():
            txt = p_log.read_text(errors="ignore").split("=== Launching")[-1].replace("\r", "\n")
            ms = re.findall(r"Step\s+(\d+):[^\n]*?loss=([0-9.]+)", txt)
            by_s = {int(s): float(v) for s, v in ms}
            if by_s:
                tail = [by_s[k] for k in sorted(by_s)[-5:]]
                out[f"pi05_{exp_tag}"] = {
                    "last_step": max(by_s),
                    "final_loss": by_s[max(by_s)],
                    "smoothed_loss": float(np.mean(tail)),
                }
        w_log = P2_TRAIN_LOG_DIR / f"p2_openwam_{exp_tag}.log"
        if w_log.is_file():
            txt = w_log.read_text(errors="ignore").split("=== Launching")[-1].replace("\r", "\n")
            ms = re.findall(r"(\d+)/1200\s+\[[^\]]+\s+loss=([0-9.]+),\s*video=([0-9.]+),\s*action=([0-9.]+)", txt)
            by_s = {int(s): (float(l), float(v), float(a)) for s, l, v, a in ms}
            if by_s:
                max_s = max(by_s)
                lo_s = max(1, max_s - 80)
                tail = [by_s[k] for k in sorted(by_s) if k >= lo_s]
                out[f"openwam_{exp_tag}"] = {
                    "last_step": max_s,
                    "smoothed_total": float(np.mean([x[0] for x in tail])),
                    "smoothed_video": float(np.mean([x[1] for x in tail])),
                    "smoothed_action": float(np.mean([x[2] for x in tail])),
                }
    return out


def plot_overview_and_heatmap(model_rows: list[dict[str, Any]], train_losses: dict[str, dict[str, float]]) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    by_key = {(r["arch"], r["exp_tag"]): r for r in model_rows}
    x = np.arange(len(EXPERIMENTS))
    x_labels = [s for _, s, _ in EXPERIMENTS]

    # Load Phase 1 swap_blocks SR if available
    p1_sr: dict[tuple[str, str], float] = {}
    if P1_METRICS_JSON.is_file():
        try:
            for r in json.loads(P1_METRICS_JSON.read_text(encoding="utf-8")):
                p1_sr[(r["arch"], r["exp_tag"])] = float(r.get("official_sr_pct") or 0.0)
        except Exception:
            pass

    # Figure 1: 2x2 Multi-Task Overview
    fig, axes = plt.subplots(2, 2, figsize=(15.8, 10.5), dpi=200)
    plt.subplots_adjust(wspace=0.25, hspace=0.34, top=0.91, bottom=0.08)
    w = 0.36

    # Panel A: 10-Task Macro-Average Official SR (%)
    ax = axes[0, 0]
    pi_sr = [float(by_key.get(("pi05", t), {}).get("mean_sr_pct") or 0.0) for t, _, _ in EXPERIMENTS]
    ow_sr = [float(by_key.get(("openwam", t), {}).get("mean_sr_pct") or 0.0) for t, _, _ in EXPERIMENTS]
    b1 = ax.bar(x - w / 2, pi_sr, w, label="Pi_05 (VLA, 10-Task Co-Trained)", color="#3b82f6", edgecolor="#1e3a8a", linewidth=0.8)
    b2 = ax.bar(x + w / 2, ow_sr, w, label="OpenWAM (WAM, 10-Task Co-Trained)", color="#f97316", edgecolor="#7c2d12", linewidth=0.8)
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            lbl = "0%" if h == 0.0 else f"{h:.1f}%"
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.8, lbl, ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(x_labels, fontsize=8.8)
    ax.set_ylabel("10-Task Mean Success Rate (%)", fontsize=10, fontweight="bold")
    ax.set_title("(A) 10-Task Macro-Average Closed-Loop Success Rate", fontsize=11, fontweight="bold")
    ax.set_ylim(0, max(max(pi_sr + ow_sr, default=40.0) * 1.25, 45.0))
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper left", fontsize=8.5, frameon=True)

    # Panel B: 10-Task Macro-Average Official Score (/ 100)
    ax = axes[0, 1]
    pi_sc = [float(by_key.get(("pi05", t), {}).get("mean_score") or 0.0) for t, _, _ in EXPERIMENTS]
    ow_sc = [float(by_key.get(("openwam", t), {}).get("mean_score") or 0.0) for t, _, _ in EXPERIMENTS]
    b1 = ax.bar(x - w / 2, pi_sc, w, label="Pi_05 (VLA, 10-Task Co-Trained)", color="#3b82f6", edgecolor="#1e3a8a", linewidth=0.8)
    b2 = ax.bar(x + w / 2, ow_sc, w, label="OpenWAM (WAM, 10-Task Co-Trained)", color="#f97316", edgecolor="#7c2d12", linewidth=0.8)
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            lbl = "0" if h == 0.0 else f"{h:.1f}"
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.8, lbl, ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(x_labels, fontsize=8.8)
    ax.set_ylabel("10-Task Mean RoboDojo Score (/ 100)", fontsize=10, fontweight="bold")
    ax.set_title("(B) 10-Task Macro-Average Official Benchmark Score", fontsize=11, fontweight="bold")
    ax.set_ylim(0, max(max(pi_sc + ow_sc, default=40.0) * 1.25, 45.0))
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper left", fontsize=8.5, frameon=True)

    # Panel C: Single-Task Pilot vs 10-Task Co-Training on `swap_blocks`
    ax = axes[1, 0]
    ow_p1 = [p1_sr.get(("openwam", t), 0.0) for t, _, _ in EXPERIMENTS]
    ow_p2 = [float(by_key.get(("openwam", t), {}).get("tasks", {}).get("swap_blocks", {}).get("sr_pct", 0.0)) for t, _, _ in EXPERIMENTS]
    pi_p2 = [float(by_key.get(("pi05", t), {}).get("tasks", {}).get("swap_blocks", {}).get("sr_pct", 0.0)) for t, _, _ in EXPERIMENTS]
    ax.plot(x, ow_p1, "o--", color="#fb923c", linewidth=1.8, label="OpenWAM Single-Task (Phase 1)")
    ax.plot(x, ow_p2, "D-", color="#ea580c", linewidth=2.3, label="OpenWAM 10-Task Co-Trained (Phase 2)")
    ax.plot(x, pi_p2, "s-", color="#2563eb", linewidth=2.0, label="Pi_05 10-Task Co-Trained (Phase 2)")
    ax.set_xticks(x)
    ax.set_xticklabels(x_labels, fontsize=8.8)
    ax.set_ylabel("swap_blocks Official SR (%)", fontsize=10, fontweight="bold")
    ax.set_title("(C) Single-Task vs 10-Task Co-Training on swap_blocks", fontsize=11, fontweight="bold")
    ax.set_ylim(0, max(max(ow_p1 + ow_p2 + pi_p2, default=55.0) * 1.2, 65.0))
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="upper left", fontsize=8.2, frameon=True)

    # Panel D: 10-Task Co-Training Flow-Matching Losses
    ax = axes[1, 1]
    ax2 = ax.twinx()
    pi_l = [train_losses.get(f"pi05_{t}", {}).get("smoothed_loss", np.nan) for t, _, _ in EXPERIMENTS]
    ow_al = [train_losses.get(f"openwam_{t}", {}).get("smoothed_action", np.nan) for t, _, _ in EXPERIMENTS]
    ow_vl = [train_losses.get(f"openwam_{t}", {}).get("smoothed_video", np.nan) for t, _, _ in EXPERIMENTS]
    l1 = ax.plot(x, pi_l, "o-", color="#2563eb", linewidth=2.2, label="Pi_05 Action Flow Loss (6k steps)")
    l2 = ax.plot(x, ow_al, "D-", color="#ea580c", linewidth=2.2, label="OpenWAM Action Flow Loss (1.2k steps)")
    l3 = ax2.plot(x, ow_vl, "s--", color="#16a34a", linewidth=2.0, label="OpenWAM Video Flow Loss (right)")
    ax.set_xticks(x)
    ax.set_xticklabels(x_labels, fontsize=8.8)
    ax.set_ylabel("10-Task Action Flow-Matching Loss", fontsize=10, fontweight="bold")
    ax2.set_ylabel("10-Task Video Flow-Matching Loss", fontsize=10, fontweight="bold", color="#15803d")
    ax.set_title("(D) 10-Task Co-Training Loss Sensitivity to Horizon", fontsize=11, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.35)
    lns = l1 + l2 + l3
    ax.legend(lns, [l.get_label() for l in lns], loc="upper left", fontsize=8.0, frameon=True)

    fig.suptitle("Phase 2: 10-Task RoboDojo Co-Training & Temporal Horizon Generalization (VLA Pi_05 vs WAM OpenWAM)", fontsize=13.2, fontweight="bold", y=0.965)
    fig.savefig(OUT_DIR / "phase2_multitask_overview.png", bbox_inches="tight")
    plt.close(fig)

    # Figure 2: Side-by-Side 10-Task x 6-Horizon SR (%) Heatmaps
    fig, axes = plt.subplots(1, 2, figsize=(16.2, 6.8), dpi=200)
    plt.subplots_adjust(wspace=0.28, top=0.86, bottom=0.14)

    for idx_a, (arch, title_a, cmap_name) in enumerate([
        ("pi05", "Pi_05 (VLA, Joint, H=50, Replan=20)", "Blues"),
        ("openwam", "OpenWAM (WAM, EE, H=32, Replan=16)", "Oranges"),
    ]):
        ax = axes[idx_a]
        mat = np.full((len(TASKS_10), len(EXPERIMENTS)), np.nan)
        for r_i, (t_key, _) in enumerate(TASKS_10):
            for c_i, (e_tag, _, _) in enumerate(EXPERIMENTS):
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

    fig.suptitle("Per-Task Closed-Loop Success Rate (%) Across All 10 RoboDojo Manipulation Tasks (20 Unseen Layouts / Cell)", fontsize=13.0, fontweight="bold", y=0.96)
    fig.savefig(OUT_DIR / "phase2_10task_heatmap.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    train_losses = parse_phase2_train_losses()
    model_rows: list[dict[str, Any]] = []

    for arch in ("pi05", "openwam"):
        for exp_tag, _, full_label in EXPERIMENTS:
            tasks_map: dict[str, Any] = {}
            for t_key, _ in TASKS_10:
                res = find_task_result(arch, exp_tag, t_key)
                if res is not None:
                    tasks_map[t_key] = res
            srs = [v["sr_pct"] for v in tasks_map.values()]
            scs = [v["score"] for v in tasks_map.values()]
            row = {
                "arch": arch,
                "exp_tag": exp_tag,
                "label": full_label,
                "completed_tasks": len(tasks_map),
                "mean_sr_pct": round(float(np.mean(srs)), 2) if srs else None,
                "mean_score": round(float(np.mean(scs)), 2) if scs else None,
                "train_loss": train_losses.get(f"{arch}_{exp_tag}", {}),
                "tasks": tasks_map,
            }
            model_rows.append(row)
            print(
                f"[{arch.upper():7s} | {exp_tag:13s}] Tasks={len(tasks_map):2d}/10 | "
                f"MeanSR={str(row['mean_sr_pct']):>6s}% | MeanScore={str(row['mean_score']):>6s} | "
                f"Train={row['train_loss']}",
                flush=True,
            )

    out_json = OUT_DIR / "phase2_complete_metrics.json"
    out_json.write_text(json.dumps(model_rows, indent=2), encoding="utf-8")
    plot_overview_and_heatmap(model_rows, train_losses)
    print(f"[OK] Saved {out_json} and Phase 2 plots under {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
