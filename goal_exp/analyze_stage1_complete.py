#!/usr/bin/env python3
"""Comprehensive Stage 1 Quantitative & Qualitative Analyzer (`Pi_05` VLA vs `OpenWAM` WAM).

Computes across all 12 Stage 1 models (2 architectures x 6 temporal goal horizons) on `swap_blocks`:
  1. Official RoboDojo binary Success Rate (`SR %`) and `score` from `_result.json`.
  2. Calibrated 3-stage Tower-of-Hanoi block-transfer progression on `cam_head` (640x480):
     - Fixed mat centers: `[(260, 280), (320, 280), (380, 280)]`
     - Pure-red cube mask `(R > 175) & (G < 75) & (B < 75)` with arm-occlusion filtering
     - Tracks settled transitions: `>=1/3` transfer, `>=2/3` transfers, `3/3` full swap, and `mean_transfers` (`/ 3.0`).
  3. Training convergence losses (`Pi_05` action flow loss; `OpenWAM` joint video + action flow losses).
  4. Generates publication-quality matplotlib comparison charts & qualitative rollout filmstrips.
"""

from __future__ import annotations

import concurrent.futures as cf
import glob
import json
import os
import re
from pathlib import Path
from typing import Any

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

EVAL_ROOT = Path("/data/yxl/eval_result/RoboDojo/swap_blocks")
TRAIN_LOG_DIR = Path("/data/yxl/logs/stage1_train")
EVAL_LOG_DIR = Path("/data/yxl/logs/stage1_eval")
OUT_DIR = Path("/data/yxl/logs/stage1_eval/report_assets")

MATS_XY = [(260, 280), (320, 280), (380, 280)]

EXPERIMENTS = [
    ("exp01_none", "Exp 0.1\nNone", "Exp 0.1 (No Goal)"),
    ("exp11_half", "Exp 1.1\nt+H/2", "Exp 1.1 (Fixed t+H/2)"),
    ("exp12_chunk", "Exp 1.2\nt+H", "Exp 1.2 (Fixed t+H)"),
    ("exp13_kf", "Exp 1.3\nKin. KF", "Exp 1.3 (Kinematic KF)"),
    ("exp14_subtask", "Exp 1.4\nSubtask", "Exp 1.4 (Semantic Subtask)"),
    ("exp15_dual", "Exp 1.5\nDual", "Exp 1.5 (Dual-Scale)"),
]


def find_best_eval_dir(arch: str, exp_tag: str) -> Path | None:
    policy_name = "Pi_05" if arch == "pi05" else "OpenWAM"
    action = "joint" if arch == "pi05" else "ee"
    ckpt_name = f"RoboDojo-{exp_tag}-arx_x5-{action}-0"
    parent = EVAL_ROOT / policy_name / "arx_x5" / f"0_ckpt_name={ckpt_name},action_type={action}"
    if not parent.exists():
        return None
    candidates = []
    for p in sorted(parent.iterdir()):
        if p.is_dir():
            vids = list(p.glob("episode_*_cam_head_*.mp4"))
            if vids:
                candidates.append((len(vids), p.name, p))
    if not candidates:
        return None
    candidates.sort(key=lambda x: (x[0], x[1]))
    return candidates[-1][2]


def _mat_occ(bgr: np.ndarray) -> tuple[bool, bool, bool]:
    b, g, r = bgr[:, :, 0], bgr[:, :, 1], bgr[:, :, 2]
    red = (r > 175) & (g < 75) & (b < 75)
    return tuple(int(red[my - 22 : my + 22, mx - 22 : mx + 22].sum()) >= 80 for mx, my in MATS_XY)


def analyze_episode_video(mp4_path_str: str) -> dict[str, Any]:
    mp4_path = Path(mp4_path_str)
    cap = cv2.VideoCapture(str(mp4_path))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frs: list[np.ndarray] = []
    idx = 0
    while True:
        if not cap.grab():
            break
        if idx % 3 == 0:
            ok, fr = cap.retrieve()
            if ok and fr is not None:
                frs.append(fr)
        idx += 1
    cap.release()

    if not frs:
        return {
            "ep_name": mp4_path.name,
            "frames": total_frames,
            "transfers": 0,
            "s1": False,
            "s2": False,
            "s3": False,
            "official_succ": "_succ" in mp4_path.name,
        }

    s0 = _mat_occ(frs[0])
    if sum(s0) != 2:
        return {
            "ep_name": mp4_path.name,
            "frames": max(total_frames, idx),
            "transfers": 0,
            "s1": False,
            "s2": False,
            "s3": False,
            "official_succ": "_succ" in mp4_path.name,
        }

    empty0 = s0.index(False)
    used0 = [i for i, v in enumerate(s0) if v]
    stage = 0
    m_freed: int | None = None
    m_other: int | None = None
    st_prev: tuple[bool, bool, bool] | None = None
    st_len = 0

    for fr in frs:
        st = _mat_occ(fr)
        if sum(st) != 2:
            st_len = 0
            continue
        st_len = st_len + 1 if st == st_prev else 1
        st_prev = st
        if st_len < 6:
            continue
        if stage == 0 and st[empty0] and sum(st[u] for u in used0) == 1:
            m_freed = [u for u in used0 if not st[u]][0]
            m_other = [u for u in used0 if st[u]][0]
            stage = 1
        elif stage == 1 and m_freed is not None and m_other is not None and st[empty0] and st[m_freed] and not st[m_other]:
            stage = 2
        elif stage == 2 and st == s0:
            stage = 3
            break

    official_succ = "_succ" in mp4_path.name
    if official_succ:
        stage = 3

    return {
        "ep_name": mp4_path.name,
        "frames": max(total_frames, idx),
        "transfers": stage,
        "s1": stage >= 1,
        "s2": stage >= 2,
        "s3": stage >= 3,
        "official_succ": official_succ,
    }


def extract_filmstrip_frames(mp4_path: Path, n_cols: int = 6) -> list[np.ndarray]:
    cap = cv2.VideoCapture(str(mp4_path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total < 2:
        cap.release()
        return []
    targets = [int(round(i * (total - 1) / (n_cols - 1))) for i in range(n_cols)]
    out = []
    t_set = set(targets)
    fetched: dict[int, np.ndarray] = {}
    for idx in range(total):
        if not cap.grab():
            break
        if idx in t_set:
            ok, frm = cap.retrieve()
            if ok and frm is not None:
                fetched[idx] = frm
    cap.release()
    for t in targets:
        if t in fetched:
            out.append(fetched[t])
    return out


def parse_training_metrics() -> dict[str, dict[str, float]]:
    metrics: dict[str, dict[str, float]] = {}
    for exp_tag, _, _ in EXPERIMENTS:
        p_log = TRAIN_LOG_DIR / f"pi05_{exp_tag}.log"
        if p_log.is_file():
            txt = p_log.read_text(errors="ignore").replace("\r", "\n")
            ms = re.findall(r"Step\s+(\d+):[^\n]*?loss=([0-9.]+)", txt)
            if ms:
                vals = [float(v) for _, v in ms]
                metrics[f"pi05_{exp_tag}"] = {
                    "final_loss": vals[-1],
                    "smoothed_loss": float(np.mean(vals[-5:])),
                }
        w_log = TRAIN_LOG_DIR / f"openwam_{exp_tag}.log"
        if w_log.is_file():
            txt = w_log.read_text(errors="ignore").replace("\r", "\n")
            ms = re.findall(r"(\d+)/500\s+\[[^\]]+\s+loss=([0-9.]+),\s*video=([0-9.]+),\s*action=([0-9.]+)", txt)
            by_step = {int(s): (float(l), float(v), float(a)) for s, l, v, a in ms}
            if by_step:
                tail = [by_step[k] for k in sorted(by_step) if k >= 450]
                last = by_step[max(by_step)]
                metrics[f"openwam_{exp_tag}"] = {
                    "step500_total": last[0],
                    "step500_video": last[1],
                    "step500_action": last[2],
                    "smoothed_total": float(np.mean([x[0] for x in tail])),
                    "smoothed_video": float(np.mean([x[1] for x in tail])),
                    "smoothed_action": float(np.mean([x[2] for x in tail])),
                }
    return metrics


def make_plots(summary_rows: list[dict[str, Any]], train_metrics: dict[str, dict[str, float]]) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    x = np.arange(len(EXPERIMENTS))
    x_labels = [short for _, short, _ in EXPERIMENTS]

    by_key = {(r["arch"], r["exp_tag"]): r for r in summary_rows}

    fig, axes = plt.subplots(2, 2, figsize=(15.6, 10.4), dpi=200)
    plt.subplots_adjust(wspace=0.25, hspace=0.34, top=0.91, bottom=0.08)

    # Panel A: Official Full-Task Binary Success Rate (%)
    ax = axes[0, 0]
    w = 0.36
    pi_sr = [float(by_key.get(("pi05", t), {}).get("official_sr_pct") or 0.0) for t, _, _ in EXPERIMENTS]
    ow_sr = [float(by_key.get(("openwam", t), {}).get("official_sr_pct") or 0.0) for t, _, _ in EXPERIMENTS]
    b1 = ax.bar(x - w / 2, pi_sr, w, label="Pi_05 (VLA, Joint, H=50)", color="#3b82f6", edgecolor="#1e3a8a", linewidth=0.8)
    b2 = ax.bar(x + w / 2, ow_sr, w, label="OpenWAM (WAM, EE, H=32)", color="#f97316", edgecolor="#7c2d12", linewidth=0.8)
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            lbl = "0%" if h == 0.0 else (f"{h:.0f}%" if abs(h - round(h)) < 0.05 else f"{h:.1f}%")
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                h + 1.0,
                lbl,
                ha="center",
                va="bottom",
                fontsize=7.6,
                fontweight="bold",
            )
    ax.set_xticks(x)
    ax.set_xticklabels(x_labels, fontsize=8.8)
    ax.set_ylabel("Official Full-Task Success Rate (%)", fontsize=10, fontweight="bold")
    ax.set_title("(A) Official RoboDojo Closed-Loop Success Rate (All 12 Stages)", fontsize=11, fontweight="bold")
    ax.set_ylim(0, max(max(pi_sr + ow_sr, default=50.0) * 1.22, 60.0))
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper left", fontsize=8.5, frameon=True)

    # Panel B: Closed-loop Mean Block Transfers (/ 3.0)
    ax = axes[0, 1]
    pi_means = [by_key.get(("pi05", t), {}).get("mean_transfers", 0.0) for t, _, _ in EXPERIMENTS]
    ow_means = [by_key.get(("openwam", t), {}).get("mean_transfers", 0.0) for t, _, _ in EXPERIMENTS]
    b1 = ax.bar(x - w / 2, pi_means, w, label="Pi_05 (VLA, Joint, H=50)", color="#3b82f6", edgecolor="#1e3a8a", linewidth=0.8)
    b2 = ax.bar(x + w / 2, ow_means, w, label="OpenWAM (WAM, EE, H=32)", color="#f97316", edgecolor="#7c2d12", linewidth=0.8)
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            if h > 0:
                ax.text(bar.get_x() + bar.get_width() / 2, h + 0.04, f"{h:.2f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(x_labels, fontsize=8.8)
    ax.set_ylabel("Mean Completed Block Transfers (out of 3)", fontsize=10, fontweight="bold")
    ax.set_title("(B) Fine-Grained Subtask Stage Progression (50 Unseen Layouts)", fontsize=11, fontweight="bold")
    ax.set_ylim(0, 3.05)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper left", fontsize=8.5, frameon=True)

    # Panel C: Stage Progression Breakdown (>=1/3, >=2/3, 3/3 Swap)
    ax = axes[1, 0]
    pi_s1 = [by_key.get(("pi05", t), {}).get("transfer_ge1_pct", 0.0) for t, _, _ in EXPERIMENTS]
    pi_s2 = [by_key.get(("pi05", t), {}).get("transfer_ge2_pct", 0.0) for t, _, _ in EXPERIMENTS]
    pi_s3 = [by_key.get(("pi05", t), {}).get("transfer_3of3_pct", 0.0) for t, _, _ in EXPERIMENTS]
    ow_s1 = [by_key.get(("openwam", t), {}).get("transfer_ge1_pct", 0.0) for t, _, _ in EXPERIMENTS]
    ow_s2 = [by_key.get(("openwam", t), {}).get("transfer_ge2_pct", 0.0) for t, _, _ in EXPERIMENTS]
    ow_s3 = [by_key.get(("openwam", t), {}).get("transfer_3of3_pct", 0.0) for t, _, _ in EXPERIMENTS]

    ax.plot(x, pi_s1, "o-", color="#2563eb", linewidth=2.0, label="Pi_05 >=1 Transfer")
    ax.plot(x, pi_s2, "s--", color="#60a5fa", linewidth=1.6, label="Pi_05 >=2 Transfers")
    ax.plot(x, pi_s3, "^:", color="#1d4ed8", linewidth=1.6, label="Pi_05 3/3 Swap")
    if any(v > 0 for v in ow_s1):
        ax.plot(x, ow_s1, "o-", color="#ea580c", linewidth=2.2, label="OpenWAM >=1 Transfer")
        ax.plot(x, ow_s2, "s--", color="#fb923c", linewidth=1.8, label="OpenWAM >=2 Transfers")
        ax.plot(x, ow_s3, "^:", color="#9a3412", linewidth=1.8, label="OpenWAM 3/3 Swap")
    ax.set_xticks(x)
    ax.set_xticklabels(x_labels, fontsize=8.8)
    ax.set_ylabel("Episode Reach Rate (%)", fontsize=10, fontweight="bold")
    ax.set_title("(C) Multi-Stage Transfer Survival Funnel", fontsize=11, fontweight="bold")
    ax.set_ylim(0, 105.0)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="upper left", fontsize=7.8, ncol=2, frameon=True)

    # Panel D: Training Loss Sensitivity (VLA Action Loss vs WAM Video & Action Loss)
    ax = axes[1, 1]
    ax2 = ax.twinx()
    pi_act_loss = [train_metrics.get(f"pi05_{t}", {}).get("smoothed_loss", np.nan) for t, _, _ in EXPERIMENTS]
    ow_act_loss = [train_metrics.get(f"openwam_{t}", {}).get("smoothed_action", np.nan) for t, _, _ in EXPERIMENTS]
    ow_vid_loss = [train_metrics.get(f"openwam_{t}", {}).get("smoothed_video", np.nan) for t, _, _ in EXPERIMENTS]

    l1 = ax.plot(x, pi_act_loss, "o-", color="#2563eb", linewidth=2.2, label="Pi_05 Action Flow Loss")
    l2 = ax.plot(x, ow_act_loss, "D-", color="#ea580c", linewidth=2.2, label="OpenWAM Action Flow Loss")
    l3 = ax2.plot(x, ow_vid_loss, "s--", color="#16a34a", linewidth=2.0, label="OpenWAM Video Flow Loss (right)")

    ax.set_xticks(x)
    ax.set_xticklabels(x_labels, fontsize=8.8)
    ax.set_ylabel("Action Flow-Matching Loss (Smoothed)", fontsize=10, fontweight="bold", color="#1e293b")
    ax2.set_ylabel("WAM Video Flow-Matching Loss", fontsize=10, fontweight="bold", color="#15803d")
    ax.set_title("(D) Mechanistic Alignment: World vs Action Flow Losses", fontsize=11, fontweight="bold")
    ax.set_ylim(0, 0.0125)
    ax2.set_ylim(0.045, 0.080)
    ax.grid(True, linestyle="--", alpha=0.35)
    lines = l1 + l2 + l3
    labels = [ln.get_label() for ln in lines]
    ax.legend(lines, labels, loc="upper right", fontsize=8.0, frameon=True)

    fig.suptitle("Stage 1 Temporal Goal Horizon Study on RoboDojo swap_blocks (VLA Pi_05 vs WAM OpenWAM)", fontsize=13.5, fontweight="bold", y=0.965)
    fig.savefig(OUT_DIR / "stage1_quant_comparison.png", bbox_inches="tight")
    plt.close(fig)


def make_best_rollout_filmstrip(
    best_ep_by_model: dict[tuple[str, str], Path],
    summary_rows: list[dict[str, Any]],
) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    by_key = {(r["arch"], r["exp_tag"]): r for r in summary_rows}
    rows_img = []
    for arch, arch_title in [("pi05", "Pi_05 (VLA, Joint, H=50)"), ("openwam", "OpenWAM (WAM, EE, H=32)")]:
        for exp_tag, _, full_label in EXPERIMENTS:
            vp = best_ep_by_model.get((arch, exp_tag))
            if vp is None or not vp.is_file():
                continue
            kfs = extract_filmstrip_frames(vp, n_cols=6)
            if len(kfs) != 6:
                continue
            row_meta = by_key.get((arch, exp_tag), {})
            sr_val = float(row_meta.get("official_sr_pct") or 0.0)
            mt_val = float(row_meta.get("mean_transfers") or 0.0)
            tiles = []
            for idx_k, frm in enumerate(kfs):
                crop = frm[110:445, 95:545]
                tile = cv2.resize(crop, (220, 164), interpolation=cv2.INTER_AREA)
                pct = int(round(idx_k * 100 / 5))
                cv2.putText(tile, f"t={pct}%", (8, 154), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (240, 240, 240), 1, cv2.LINE_AA)
                tiles.append(tile)
            strip = np.concatenate(tiles, axis=1)
            banner = np.full((28, strip.shape[1], 3), (28, 32, 38), dtype=np.uint8)
            header_txt = f"{arch_title}  |  {full_label}   [Official SR: {sr_val:.1f}%  |  Mean Transfers: {mt_val:.2f} / 3.00]"
            accent_bgr = (250, 165, 96) if arch == "pi05" else (70, 165, 255)
            cv2.putText(banner, header_txt, (12, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.54, accent_bgr, 1, cv2.LINE_AA)
            rows_img.append(np.concatenate([banner, strip], axis=0))
    if rows_img:
        grid = np.concatenate(rows_img, axis=0)
        cv2.imwrite(str(OUT_DIR / "stage1_rollout_filmstrip.png"), grid)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    train_metrics = parse_training_metrics()
    summary_rows: list[dict[str, Any]] = []
    best_ep_by_model: dict[tuple[str, str], Path] = {}

    with cf.ProcessPoolExecutor(max_workers=16) as pool:
        for arch in ("pi05", "openwam"):
            for exp_tag, _, full_label in EXPERIMENTS:
                edir = find_best_eval_dir(arch, exp_tag)
                t_m = train_metrics.get(f"{arch}_{exp_tag}", {})
                if edir is None:
                    summary_rows.append({
                        "arch": arch,
                        "exp_tag": exp_tag,
                        "label": full_label,
                        "num_episodes": 0,
                        "official_sr_pct": None,
                        "official_score": None,
                        "mean_transfers": 0.0,
                        "transfer_ge1_pct": 0.0,
                        "transfer_ge2_pct": 0.0,
                        "transfer_3of3_pct": 0.0,
                        "mean_frames": 0.0,
                        "train_metrics": t_m,
                    })
                    continue

                vids = sorted(edir.glob("episode_*_cam_head_*.mp4"))
                ep_results = list(pool.map(analyze_episode_video, [str(v) for v in vids]))

                # Pick highest-transfer representative episode for filmstrip
                if vids and ep_results:
                    best_i = max(range(len(ep_results)), key=lambda i: (int(ep_results[i]["official_succ"]), ep_results[i]["transfers"], ep_results[i]["frames"]))
                    best_ep_by_model[(arch, exp_tag)] = vids[best_i]

                rjson = edir / "_result.json"
                official_sr_pct = None
                official_score = None
                if rjson.is_file():
                    try:
                        d = json.loads(rjson.read_text(encoding="utf-8"))
                        official_sr_pct = round(100.0 * float(d.get("success_rate", 0.0)), 2)
                        official_score = round(float(d.get("score", 0.0)), 2)
                    except Exception:
                        pass
                if official_sr_pct is None and ep_results:
                    official_sr_pct = round(100.0 * sum(1 for x in ep_results if x["official_succ"]) / len(ep_results), 2)

                n = max(1, len(ep_results))
                row = {
                    "arch": arch,
                    "exp_tag": exp_tag,
                    "label": full_label,
                    "eval_dir": str(edir),
                    "num_episodes": len(ep_results),
                    "official_sr_pct": official_sr_pct,
                    "official_score": official_score,
                    "mean_transfers": round(float(np.mean([x["transfers"] for x in ep_results])), 3) if ep_results else 0.0,
                    "transfer_ge1_pct": round(100.0 * sum(1 for x in ep_results if x["s1"]) / n, 1),
                    "transfer_ge2_pct": round(100.0 * sum(1 for x in ep_results if x["s2"]) / n, 1),
                    "transfer_3of3_pct": round(100.0 * sum(1 for x in ep_results if x["s3"]) / n, 1),
                    "mean_frames": round(float(np.mean([x["frames"] for x in ep_results])), 1) if ep_results else 0.0,
                    "train_metrics": t_m,
                }
                summary_rows.append(row)
                print(
                    f"[{arch.upper():7s} | {exp_tag:13s}] N={row['num_episodes']:2d} | "
                    f"SR={str(row['official_sr_pct']):>5s}% | MeanTr={row['mean_transfers']:.2f}/3 | "
                    f">=1:{row['transfer_ge1_pct']:4.1f}% >=2:{row['transfer_ge2_pct']:4.1f}% 3/3:{row['transfer_3of3_pct']:4.1f}%",
                    flush=True,
                )

    out_json = OUT_DIR / "stage1_complete_metrics.json"
    out_json.write_text(json.dumps(summary_rows, indent=2), encoding="utf-8")
    make_plots(summary_rows, train_metrics)
    make_best_rollout_filmstrip(best_ep_by_model, summary_rows)
    print(f"[OK] Wrote {out_json} and plots under {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
