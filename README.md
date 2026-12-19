# Goal4Manip: Controlled-Variable Study on Goal-Conditioned VLA vs. WAM

Codebase, model conditioning implementations, upstream patches, and resolved training configurations for **Goal4Manip** — a controlled-variable study comparing **Vision-Language-Action (`Pi_0.5` / OpenPI)** and **World-Action Models (`OpenWAM` / Wan2.2-TI2V-5B)** across six visual goal temporal horizons on the bimanual **RoboDojo (`arx_x5`)** manipulation benchmark.

> 🔒 **Interactive Visual Research Board**: [https://yaoxinglin6.github.io/Goal4Manip/](https://yaoxinglin6.github.io/Goal4Manip/) *(AES-256-GCM password-protected)*

---

## Repository Structure

```text
Goal4Manip/
├── configs/                                      # Resolved training & experiment configurations
│   ├── experiment_training_matrix.yaml           # Master spec across Stage 1, Phase 2 & 5-Epoch scaling
│   ├── pi05/
│   │   └── pi05_training_configs.yaml            # All 24 Pi_0.5 (Stage 1 + Phase 2 6k/20k/40k) recipes
│   └── openwam/
│       ├── stage1_swap_blocks/                   # 6 saved Hydra configs for single-task Stage 1
│       ├── phase2_cotrain10_150steps/            # 6 saved Hydra configs for 10-task initial run
│       ├── phase2_cotrain10_20k/                 # 6 saved Hydra configs for 20k full-convergence run
│       ├── phase2_cotrain10_40k/                 # 6 saved Hydra configs for 20k->40k warm-start continuation
│       └── phase2_cotrain10_official_5ep/        # Official 5-Epoch (Global Batch=128, 12,680 steps) Hydra config
├── goal_exp/                                     # End-to-end data processing, training & eval orchestrators
│   ├── stage1_goals.py                           # Unified 6-horizon Goal frame & kinematic/subtask extractor
│   ├── build_phase2_10tasks_datasets.py          # 10-task joint dataset & zero-leakage oracle goal bank builder
│   ├── finalize_and_verify_phase2_data.py        # Dataset integrity & goal index verification
│   ├── run_stage1_train.py                       # Stage 1 multi-GPU training launcher (12 models)
│   ├── run_stage1_eval.py                        # Stage 1 closed-loop physics simulator eval scheduler
│   ├── run_phase2_pipeline.py                    # Phase 2 10-task training + 2,400-episode closed-loop scheduler
│   ├── run_phase2_20k_cluster.py                 # Dual-node (pku04 + a800) 20k full-convergence train & eval orchestrator
│   ├── run_phase2_40k_cluster.py                 # Dual-node 20k->40k warm-start continuation orchestrator (with --drain)
│   ├── run_openwam_official5ep_cont.py           # 8xA800 official 5-Epoch warm-start continuation orchestrator
│   ├── analyze_swap_blocks_rollouts.py           # Fine-grained 12-stage FSM & block-transfer funnel analyzer
│   ├── analyze_stage1_complete.py                # Stage 1 metrics & loss-alignment aggregator
│   ├── analyze_phase2_10tasks.py                 # Phase 2 10-task x 12-model quantitative aggregator (short-step)
│   └── analyze_phase2_20k.py                     # Phase 2 20k full-convergence metrics, heatmap & loss curve analyzer
├── xpolicylab/                                   # Modified & added Goal-Conditioned VLA / WAM policy modules
│   └── policy/
│       ├── Pi_05/                                # Goal-conditioned OpenPI (Pi_0.5, Joint-Space, H=50)
│       │   ├── deploy.yml
│       │   ├── model.py                          # Online closed-loop Goal RGB scheduler during rollout
│       │   └── openpi/
│       │       ├── scripts/{train.py,process_data.py}
│       │       └── src/openpi/
│       │           ├── models/pi0_config.py
│       │           ├── policies/{aloha_policy.py,stage1_goal_transforms.py}
│       │           └── training/{config.py,data_loader.py}
│       └── OpenWAM/                              # Goal-conditioned OpenWAM (Wan2.2-TI2V-5B, EE-Space, H=32)
│           ├── deploy.py
│           ├── model.py                          # Online closed-loop Goal RGB prefix conditioning
│           └── OpenWAM/
│               ├── configs/{train.yaml,dataloader/robodojo.yaml,model/video_backbone/wan22_ti2v_5b.yaml}
│               └── openwam/
│                   ├── dataloader/robodojo.py
│                   └── model/
│                       ├── architectures/base.py
│                       └── video_backbone/{wan_backbone.py,wan/conditioning.py,wan/variants/ti2v.py}
├── robodojo_harness/                             # RoboDojo closed-loop evaluation harness fixes
│   ├── scripts/install.sh
│   ├── src/eval_client/video_workspace.py
│   └── utils/result_lock.py
└── patches/                                      # Direct git patches against upstream base commits
    ├── xpolicylab_pi05_openwam_goal_conditioning.patch   # Base: XPolicyLab @ 6c6fb8ec
    └── robodojo_eval_harness.patch                       # Base: RoboDojo   @ a2bf7a7e
```

---

## Controlled Goal Temporal Horizons (`STAGE1_GOAL_MODE`)

All models share the exact same head-camera (`cam_high`) visual goal extraction logic implemented in `goal_exp/stage1_goals.py`:

| Exp Tag | `STAGE1_GOAL_MODE` | `Pi_0.5` (`H=50`) Lookahead | `OpenWAM` (`H=32`) Lookahead | Conditioning Specification |
| :--- | :--- | :--- | :--- | :--- |
| `exp01_none` | `none` | — | — | Baseline without future visual goal |
| `exp11_half` | `fixed_half` | `min(t + 25, T - 1)` | `min(t + 16, T - 1)` | Midpoint of model prediction window (`t + H/2`) |
| `exp12_chunk` | `fixed_chunk` | `min(t + 50, T - 1)` | `min(t + 32, T - 1)` | Endpoint of model prediction window (`t + H`) |
| `exp13_kf` | `kinematic_kf` | Next kinematic KF | Next kinematic KF | Gripper contact transition or local EE velocity extremum |
| `exp14_subtask` | `semantic_subtask` | Subtask boundary | Subtask boundary | Post-release stable placement end-frame of current subtask |
| `exp15_dual` | `dual_scale` | `[KF, Subtask]` (2 frames) | `[KF, Subtask]` (2 frames) | Simultaneous near kinematic keyframe + far semantic subtask |

---

## Reproducing Upstream Environment & Applying Patches

```bash
# 1. Apply evaluation harness patch on RoboDojo (base commit a2bf7a7e)
cd /path/to/RoboDojo
git apply /path/to/Goal4Manip/patches/robodojo_eval_harness.patch

# 2. Apply Pi_0.5 & OpenWAM Goal-Conditioning patch on XPolicyLab (base commit 6c6fb8ec)
cd /path/to/RoboDojo/XPolicyLab
git apply /path/to/Goal4Manip/patches/xpolicylab_pi05_openwam_goal_conditioning.patch
```

## Launching Training & Closed-Loop Evaluation

* **Stage 1 (`swap_blocks`, 12 models × 50 closed-loop rollouts)**:
  * Training: `python goal_exp/run_stage1_train.py`
  * Closed-loop Eval: `python goal_exp/run_stage1_eval.py`
* **Phase 2 (`cotrain10`, 10 tasks, 12 models × 200 closed-loop rollouts)**:
  * Dataset & Oracle Bank Preparation: `python goal_exp/build_phase2_10tasks_datasets.py`
  * Joint Training & 2,400-Episode Eval (Short-Step): `python goal_exp/run_phase2_pipeline.py`
  * Dual-Node 20,000-Step Full-Convergence Training & 2,400-Episode Eval: `python goal_exp/run_phase2_20k_cluster.py --node pku04`
  * Dual-Node 40,000-Step Warm-Start Continuation (`20k -> 40k`, supports `--drain`): `python goal_exp/run_phase2_40k_cluster.py --node pku04`
  * 20k Metrics & Per-Model Loss Curve Analysis: `python goal_exp/analyze_phase2_20k.py`
  * Official 5-Epoch (`Global Batch=128`, `12,680` steps) OpenWAM Scaling Continuation: `python goal_exp/run_openwam_official5ep_cont.py`
