#!/usr/bin/env python3
"""Autonomous Post-Phase2 Watcher & OpenWAM Official-Standard (5-Epoch) Continuation Orchestrator.

Workflow:
  1. Passive CPU-only Wait (`0 MiB` VRAM):
     Waits until the active Phase 2 closed-loop evaluation (`run_phase2_pipeline.py`, 120/120 jobs)
     finishes completely and all child `eval.sh` / simulator processes exit cleanly.
  2. Snapshot Step-1200 Baseline:
     Runs `analyze_phase2_10tasks.py` and archives a permanent copy of the `step_1200` (150 opt-step)
     results & figures under `/data/yxl/logs/phase2_eval/report_assets_step1200_baseline/`.
  3. Official-Standard Warm-Start Continuation (`training.num_epochs=5`, `lr=1e-4`, `Global Batch=128`)
     + 8-GPU Co-Located Closed-Loop Re-Evaluation (10 tasks x 20 unseen layouts per model):
     Executed in two clean waves so headline results land halfway through while completing all 6 models:
       - Wave 1 (Core Trio): `exp01_none`, `exp12_chunk`, `exp15_dual` -> Train (5 ep) -> Eval (30 jobs)
       - Wave 2 (Remaining Horizons): `exp14_subtask`, `exp13_kf`, `exp11_half` -> Train (5 ep) -> Eval (30 jobs)
     Includes automatic 3-tier OOM fallback (always preserving exact `Global Batch = 128` and `num_epochs = 5`)
     and external-user GPU courtesy detection.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import time
from typing import Any

MASTER_LOG = Path("/data/yxl/logs/openwam_cont5ep_orchestrator.log")
P2_MASTER_LOG = Path("/data/yxl/logs/phase2_orchestrator.log")
CONT_TRAIN_LOG_DIR = Path("/data/yxl/logs/openwam_cont5ep_train")
CONT_EVAL_LOG_DIR = Path("/data/yxl/logs/openwam_cont5ep_eval")

PI05_CKPT_BASE = Path("/data/yxl/checkpoints/stage1/Pi_05")
OPENWAM_CKPT_BASE = Path("/data/yxl/checkpoints/stage1/OpenWAM")
EVAL_RESULT_ROOT = Path("/data/yxl/eval_result/RoboDojo")
REPORT_OUT_DIR = Path("/data/yxl/logs/phase2_eval/report_assets_official5ep")

TASKS_10 = [
    "organize_table",
    "swap_blocks",
    "play_stacking_toy",
    "fill_egg_holder",
    "classify_objects",
    "fill_pen_holder",
    "put_bottles_into_dustbin",
    "pack_objects_into_box",
    "sort_nesting_dolls_by_size",
    "play_tic_tac_toe",
]

EXPS_6 = {
    "exp01_none": "none",
    "exp11_half": "fixed_half",
    "exp12_chunk": "fixed_chunk",
    "exp13_kf": "kinematic_kf",
    "exp14_subtask": "semantic_subtask",
    "exp15_dual": "dual_scale",
}

WAVES = [
    ["exp01_none", "exp12_chunk", "exp15_dual"],
    ["exp14_subtask", "exp13_kf", "exp11_half"],
]

EVAL_EPISODES_PER_TASK = 20
OFFICIAL_GLOBAL_BATCH = 128
OFFICIAL_NUM_EPOCHS = 5
OFFICIAL_LR = "1e-4"


def log_line(msg: str) -> None:
    MASTER_LOG.parent.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    full = f"[{stamp}] {msg}"
    print(full, flush=True)
    with open(MASTER_LOG, "a", encoding="utf-8") as fp:
        fp.write(full + "\n")


def query_external_busy_gpus() -> set[int]:
    """Return GPU indices currently occupied by any non-yaoxinglin process."""
    my_uid = os.getuid()
    busy: set[int] = set()
    try:
        mem_out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"],
            text=True,
        )
        uuid_to_idx: dict[str, int] = {}
        for ln in mem_out.strip().splitlines():
            parts = [x.strip() for x in ln.split(",")]
            if len(parts) == 2:
                uuid_to_idx[parts[1]] = int(parts[0])
        comp_out = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader"],
            text=True,
        )
        for ln in comp_out.strip().splitlines():
            parts = [x.strip() for x in ln.split(",")]
            if len(parts) == 2 and parts[1].isdigit():
                gidx = uuid_to_idx.get(parts[0])
                pdir = Path(f"/proc/{parts[1]}")
                if gidx is not None and pdir.exists() and pdir.stat().st_uid != my_uid:
                    busy.add(gidx)
        pmon_out = subprocess.check_output(["nvidia-smi", "pmon", "-c", "1"], text=True)
        for ln in pmon_out.splitlines():
            cols = ln.strip().split()
            if len(cols) >= 2 and cols[0].isdigit() and cols[1].isdigit():
                pdir = Path(f"/proc/{cols[1]}")
                if pdir.exists() and pdir.stat().st_uid != my_uid:
                    busy.add(int(cols[0]))
    except Exception:
        pass
    return busy


def query_gpu_free_mib() -> dict[int, int]:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"],
        text=True,
    )
    res: dict[int, int] = {}
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == 2:
            res[int(parts[0])] = int(parts[1])
    return res


def count_completed_phase2_evals() -> int:
    done = 0
    for arch in ("pi05", "openwam"):
        pol = "Pi_05" if arch == "pi05" else "OpenWAM"
        act = "joint" if arch == "pi05" else "ee"
        for exp_tag in EXPS_6:
            ckpt = f"RoboDojo-cotrain10_{exp_tag}-arx_x5-{act}-0"
            for task_name in TASKS_10:
                parent = EVAL_RESULT_ROOT / task_name / pol / "arx_x5" / f"0_ckpt_name={ckpt},action_type={act}"
                if not parent.exists():
                    continue
                ok = False
                for rj in parent.glob("*/_result.json"):
                    try:
                        d = json.loads(rj.read_text(encoding="utf-8"))
                        if "success_rate" in d:
                            done_eps = max(
                                int(d.get("eval_time", 0)),
                                len(d.get("details", {})) + int(d.get("unstable_nums", 0)),
                            )
                            if done_eps >= EVAL_EPISODES_PER_TASK or len(d.get("details", {})) >= EVAL_EPISODES_PER_TASK - 2:
                                ok = True
                                break
                    except Exception:
                        continue
                if ok:
                    done += 1
    return done


def scan_phase2_processes() -> tuple[bool, int]:
    """Return (phase2_orchestrator_alive, active_eval_worker_count) for current user."""
    my_uid = os.getuid()
    my_pid = os.getpid()
    orch_alive = False
    eval_workers = 0
    for p in Path("/proc").iterdir():
        if not p.name.isdigit() or int(p.name) == my_pid:
            continue
        try:
            if p.stat().st_uid != my_uid:
                continue
            parts = [x.decode("utf-8", errors="ignore") for x in (p / "cmdline").read_bytes().split(b"\x00") if x]
            if not parts:
                continue
            exe_base = os.path.basename(parts[0])
            # Ignore the long-lived tmux server process whose initial argv retains the first session command
            if exe_base.startswith("tmux"):
                continue
            cmd = " ".join(parts)
            if ("run_phase2_pipeline.py" in cmd or "wait_others_and_resume_phase2.py" in cmd) and "python" in exe_base:
                orch_alive = True
            elif any(k in cmd for k in ("eval.sh RoboDojo", "setup_policy_server.py", "setup_env_client.sh")):
                eval_workers += 1
        except Exception:
            continue
    return orch_alive, eval_workers


def wait_for_phase2_completion() -> None:
    log_line("=== Passive Watcher Started: Waiting for Phase 2 (120/120 evals) to finish cleanly (0 GPU VRAM used) ===")
    consec_quiet = 0
    last_report = 0.0
    while True:
        done_cnt = count_completed_phase2_evals()
        orch_alive, eval_workers = scan_phase2_processes()
        p2_log_complete = False
        if P2_MASTER_LOG.is_file():
            try:
                tail_txt = P2_MASTER_LOG.read_bytes()[-8192:].decode("utf-8", errors="ignore")
                p2_log_complete = "PHASE 2 10-TASK TRAINING & EVALUATION 100% COMPLETE" in tail_txt
            except Exception:
                pass

        if not orch_alive and eval_workers == 0 and (done_cnt >= 120 or p2_log_complete):
            consec_quiet += 1
            needed_checks = 1 if (done_cnt >= 120 and p2_log_complete) else 2
            log_line(
                f"[WAIT-PHASE2] Completion detected ({consec_quiet}/{needed_checks}): done={done_cnt}/120, "
                f"orch_alive={orch_alive}, eval_workers={eval_workers}, log_complete={p2_log_complete}"
            )
            if consec_quiet >= needed_checks:
                log_line("[WAIT-PHASE2] Phase 2 evaluation 100% finished and all GPUs released! Proceeding.")
                return
        else:
            consec_quiet = 0
            if time.time() - last_report >= 300.0:
                last_report = time.time()
                log_line(
                    f"[WAIT-PHASE2] Still waiting: Phase 2 eval {done_cnt}/120 done | "
                    f"orch_alive={orch_alive} | active_eval_procs={eval_workers}"
                )
        time.sleep(30.0)


def snapshot_step1200_baseline() -> None:
    analyzer = Path("/data/yxl/repos/goal_exp/analyze_phase2_10tasks.py")
    if analyzer.is_file():
        for py_cand in (
            "/data/yxl/conda_envs/RoboDojo/bin/python",
            "/data/yxl/miniconda3/bin/python",
            "/data/yxl/conda_envs/pi05_venv/bin/python",
        ):
            if Path(py_cand).is_file():
                log_line(f"[SNAPSHOT] Running analyze_phase2_10tasks.py via {py_cand}...")
                res = subprocess.run([py_cand, str(analyzer)], capture_output=True, text=True)
                log_line(f"[SNAPSHOT] analyze_phase2_10tasks.py exited rc={res.returncode}")
                if res.returncode == 0:
                    break
    src_dir = Path("/data/yxl/logs/phase2_eval/report_assets")
    bak_dir = Path("/data/yxl/logs/phase2_eval/report_assets_step1200_baseline")
    if src_dir.is_dir():
        bak_dir.mkdir(parents=True, exist_ok=True)
        for item in src_dir.iterdir():
            if item.is_file():
                shutil.copy2(item, bak_dir / item.name)
        log_line(f"[SNAPSHOT] Archived step_1200 baseline metrics & figures -> {bak_dir}")


def resolve_step1200_warmstart_dir(exp_tag: str) -> Path:
    base = OPENWAM_CKPT_BASE / f"RoboDojo-cotrain10_{exp_tag}-arx_x5-ee-0"
    cands = sorted(
        p for p in base.iterdir()
        if p.is_dir() and (p / "config.yaml").is_file() and (p / "checkpoint_step_1200.safetensors").is_file()
    )
    if not cands:
        raise FileNotFoundError(f"Missing step_1200 warm-start checkpoint under {base}")
    return cands[-1]


def cont_ckpt_name(exp_tag: str) -> str:
    return f"RoboDojo-cotrain10_5ep_{exp_tag}-arx_x5-ee-0"


def find_completed_5ep_ckpt_dir(exp_tag: str) -> Path | None:
    root = OPENWAM_CKPT_BASE / cont_ckpt_name(exp_tag)
    if not root.exists():
        return None
    cands: list[Path] = []
    for sub in sorted(root.iterdir()):
        if not sub.is_dir() or not (sub / "config.yaml").is_file():
            continue
        marker = sub / "_TRAINING_5EP_COMPLETE.json"
        if marker.is_file():
            sf = sorted(sub.glob("checkpoint_step_*.safetensors"))
            if sf and sf[-1].stat().st_size >= 15_000_000_000:
                cands.append(sub)
    return cands[-1] if cands else None


def wait_for_training_gpus() -> tuple[list[int], int]:
    """Wait until either 8 GPUs (preferred) or at least 4 GPUs are free of external users."""
    last_msg = 0.0
    settle_tries = 0
    while True:
        ext_busy = query_external_busy_gpus()
        free_mib = query_gpu_free_mib()
        usable = [g for g in range(8) if g not in ext_busy and free_mib.get(g, 0) >= 44000]
        if len(usable) == 8:
            min_f = min(free_mib[g] for g in usable)
            if min_f < 75000 and settle_tries < 3:
                settle_tries += 1
                time.sleep(10.0)
                continue
            return usable, min_f
        if len(usable) >= 4:
            chosen = usable[:4]
            return chosen, min(free_mib[g] for g in chosen)
        if time.time() - last_msg >= 120.0:
            last_msg = time.time()
            log_line(f"[GPU-WAIT] Waiting for >=4 usable GPUs (currently usable={usable}, ext_busy={sorted(ext_busy)})")
        time.sleep(30.0)


def train_one_openwam_official5ep(exp_tag: str, port_offset: int) -> Path:
    existing = find_completed_5ep_ckpt_dir(exp_tag)
    if existing is not None:
        log_line(f"[SKIP-5EP-TRAIN] {exp_tag} already completed at {existing}")
        return existing

    warmstart_dir = resolve_step1200_warmstart_dir(exp_tag)
    goal_mode = EXPS_6[exp_tag]
    out_root = OPENWAM_CKPT_BASE / cont_ckpt_name(exp_tag)
    out_root.mkdir(parents=True, exist_ok=True)
    CONT_TRAIN_LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_path = CONT_TRAIN_LOG_DIR / f"cont5ep_openwam_{exp_tag}.log"

    # 3-tier OOM-resilient configs, all maintaining exact Official Global Batch = 128 & num_epochs = 5:
    # Tier 0: Pure GPU, batch_size=16 (on 8 GPUs -> ga=1)
    # Tier 1: Pure GPU, batch_size=8  (on 8 GPUs -> ga=2; on 4 GPUs -> ga=4)
    # Tier 2: CPU optimizer offload, batch_size=4 (on 8 GPUs -> ga=4; on 4 GPUs -> ga=8)
    for tier in (0, 1, 2):
        gpus, min_free = wait_for_training_gpus()
        nproc = len(gpus)
        if tier == 0 and (nproc < 8 or min_free < 70000):
            continue
        if tier == 1 and min_free < 58000:
            continue

        if tier == 0:
            per_gpu_bs = 16
            grad_accum = OFFICIAL_GLOBAL_BATCH // (nproc * per_gpu_bs)
            mem_args = [
                f"training.batch_size={per_gpu_bs}",
                f"training.gradient_accumulation_steps={grad_accum}",
                "training.offload_optimizer_device=none",
                "training.initialize_model_on_cpu=false",
            ]
        elif tier == 1:
            per_gpu_bs = 8
            grad_accum = OFFICIAL_GLOBAL_BATCH // (nproc * per_gpu_bs)
            mem_args = [
                f"training.batch_size={per_gpu_bs}",
                f"training.gradient_accumulation_steps={grad_accum}",
                "training.offload_optimizer_device=none",
                "training.initialize_model_on_cpu=true",
            ]
        else:
            per_gpu_bs = 4
            grad_accum = OFFICIAL_GLOBAL_BATCH // (nproc * per_gpu_bs)
            mem_args = [
                f"training.batch_size={per_gpu_bs}",
                f"training.gradient_accumulation_steps={grad_accum}",
                "training.offload_optimizer_device=cpu",
                "training.initialize_model_on_cpu=true",
            ]

        gpu_str = ",".join(str(g) for g in gpus)
        master_port = 29660 + port_offset * 3 + tier
        env = os.environ.copy()
        env["PATH"] = f"/data/yxl/miniconda3/bin:{env.get('PATH', '')}"
        env["HF_HOME"] = "/data/yxl/cache/huggingface"
        env["HF_ENDPOINT"] = "https://hf-mirror.com"
        env["TORCH_EXTENSIONS_DIR"] = "/data/yxl/cache/torch_extensions"
        env["WANDB_MODE"] = "disabled"
        env["CUDA_VISIBLE_DEVICES"] = gpu_str
        env["STAGE1_GOAL_MODE"] = goal_mode
        env["MASTER_ADDR"] = "127.0.0.1"
        env["MASTER_PORT"] = str(master_port)
        env["OMP_NUM_THREADS"] = "8"
        env["TOKENIZERS_PARALLELISM"] = "false"
        env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

        cmd = [
            "/data/yxl/conda_envs/openwam/bin/torchrun",
            "--nnodes",
            "1",
            "--nproc_per_node",
            str(nproc),
            "--node_rank",
            "0",
            "--master_addr",
            "127.0.0.1",
            "--master_port",
            str(master_port),
            "scripts/train.py",
            "dataloader=robodojo",
            "dataloader.dataset_dir=/data/yxl/datasets/RoboDojo/data/RoboDojo",
            f"training.finetune_ckpt_path={warmstart_dir}",
            f"training.output_path={out_root}",
            f"training.num_epochs={OFFICIAL_NUM_EPOCHS}",
            "training.max_steps=null",
            f"training.learning_rate={OFFICIAL_LR}",
            "training.lr_scheduler=cosine",
            "training.warmup_ratio=0.05",
            "training.lr_min_ratio=0.01",
            "training.weight_decay=0.01",
            "training.max_grad_norm=1.0",
            "training.save_steps=2000",
            "training.keep_last_k_ckpts=2",
            "training.dataset_num_workers=8",
            *mem_args,
            "project.seed=42",
            "project.wandb.project=null",
        ]
        cwd = "/data/yxl/repos/RoboDojo/XPolicyLab/policy/OpenWAM/OpenWAM"

        log_line(
            f"[LAUNCH-5EP-TRAIN] exp={exp_tag} (goal={goal_mode}) | tier={tier} | GPUs={gpus} "
            f"(bs={per_gpu_bs}, ga={grad_accum}, global_bs={nproc * per_gpu_bs * grad_accum}) | warmstart={warmstart_dir.name}"
        )
        before_subs = {p for p in out_root.iterdir() if p.is_dir()}
        with open(log_path, "a", encoding="utf-8", buffering=1) as fp:
            fp.write(f"\n=== Launching 5-Epoch Official Continuation {exp_tag} (tier={tier}) on GPUs {gpus} at {datetime.now().isoformat()} ===\n")
            fp.write("CMD: " + " ".join(cmd) + "\n\n")
            proc = subprocess.Popen(cmd, cwd=cwd, env=env, stdout=fp, stderr=subprocess.STDOUT, start_new_session=True)

            last_prog = 0.0
            while proc.poll() is None:
                if time.time() - last_prog >= 300.0:
                    last_prog = time.time()
                    try:
                        tail_b = log_path.read_bytes()[-4096:].decode("utf-8", errors="ignore").replace("\r", "\n")
                        lines = [x.strip() for x in tail_b.splitlines() if "Training:" in x or "[checkpoint]" in x]
                        if lines:
                            log_line(f"[TRAIN-PROG] {exp_tag} (tier={tier}): {lines[-1][:140]}")
                    except Exception:
                        pass
                time.sleep(10.0)

        rc = proc.returncode
        # Check if "[checkpoint] Saved final:" succeeded in the newly created run dir
        after_subs = sorted([p for p in out_root.iterdir() if p.is_dir() and p not in before_subs])
        target_sub = after_subs[-1] if after_subs else (sorted([p for p in out_root.iterdir() if p.is_dir()])[-1] if any(p.is_dir() for p in out_root.iterdir()) else None)
        tail_txt = log_path.read_bytes()[-16384:].decode("utf-8", errors="ignore") if log_path.is_file() else ""

        if rc == 0 and target_sub is not None and "Saved final:" in tail_txt:
            sfs = sorted(target_sub.glob("checkpoint_step_*.safetensors"))
            if sfs and sfs[-1].stat().st_size >= 15_000_000_000:
                meta = {
                    "completed_at": datetime.now().isoformat(),
                    "exp_tag": exp_tag,
                    "goal_mode": goal_mode,
                    "num_epochs": OFFICIAL_NUM_EPOCHS,
                    "learning_rate": OFFICIAL_LR,
                    "global_batch_size": OFFICIAL_GLOBAL_BATCH,
                    "tier": tier,
                    "warmstart_from": str(warmstart_dir),
                    "final_checkpoint": str(sfs[-1]),
                }
                (target_sub / "_TRAINING_5EP_COMPLETE.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
                log_line(f"[DONE-5EP-TRAIN] {exp_tag} finished 5 epochs cleanly -> {sfs[-1]}")
                return target_sub

        log_line(f"[WARN-5EP-TRAIN] {exp_tag} tier={tier} exited rc={rc}; cleaning process group and checking fallback tier...")
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except Exception:
            pass
        time.sleep(20.0)

    raise RuntimeError(f"All 3 VRAM tiers failed for 5-epoch continuation of {exp_tag}! Check {log_path}")


@dataclass
class ContEvalJob:
    job_id: str
    exp_tag: str
    goal_mode: str
    task_name: str
    ckpt_dir: Path
    proc: subprocess.Popen | None = None
    gpus: list[int] = field(default_factory=list)
    log_path: Path | None = None
    retries: int = 0

    @property
    def ckpt_name(self) -> str:
        return cont_ckpt_name(self.exp_tag)

    def find_result_json(self) -> Path | None:
        parent = (
            EVAL_RESULT_ROOT
            / self.task_name
            / "OpenWAM"
            / "arx_x5"
            / f"0_ckpt_name={self.ckpt_name},action_type=ee"
        )
        if not parent.exists():
            return None
        for c in reversed(sorted(parent.glob("*/_result.json"))):
            try:
                d = json.loads(c.read_text(encoding="utf-8"))
                if "success_rate" in d:
                    done_eps = max(
                        int(d.get("eval_time", 0)),
                        len(d.get("details", {})) + int(d.get("unstable_nums", 0)),
                    )
                    if done_eps >= EVAL_EPISODES_PER_TASK or len(d.get("details", {})) >= EVAL_EPISODES_PER_TASK - 2:
                        return c
            except Exception:
                continue
        return None


def launch_cont_eval_job(job: ContEvalJob, gpus: list[int]) -> None:
    CONT_EVAL_LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_path = CONT_EVAL_LOG_DIR / f"{job.job_id}.log"
    job.log_path = log_path
    job.gpus = gpus
    pol_gpu, env_gpu = str(gpus[0]), str(gpus[-1])

    env = os.environ.copy()
    env["PATH"] = f"/data/yxl/miniconda3/bin:{env.get('PATH', '')}"
    env["LD_LIBRARY_PATH"] = f"/data/yxl/conda_envs/RoboDojo/lib:{env.get('LD_LIBRARY_PATH', '')}"
    env["HF_HOME"] = "/data/yxl/cache/huggingface"
    env["HF_ENDPOINT"] = "https://hf-mirror.com"
    env["STAGE1_GOAL_MODE"] = job.goal_mode
    env["STAGE1_ORACLE_REF_DIR"] = f"/data/yxl/datasets/RoboDojo/oracle_ref_bank/{job.task_name}"
    env["EVAL_ENV_TYPE"] = "sim"
    env["EVAL_NUM"] = str(EVAL_EPISODES_PER_TASK)
    env["OPENWAM_CKPT_DIR"] = str(job.ckpt_dir)
    env["OPENWAM_REPLAN_STEPS"] = "16"
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

    cmd = [
        "bash",
        "eval.sh",
        "RoboDojo",
        job.task_name,
        job.ckpt_name,
        "arx_x5",
        "ee",
        "0",
        pol_gpu,
        env_gpu,
        "/data/yxl/conda_envs/openwam",
        "/data/yxl/conda_envs/RoboDojo",
    ]
    cwd = "/data/yxl/repos/RoboDojo/XPolicyLab/policy/OpenWAM"
    fp = open(log_path, "a", encoding="utf-8", buffering=1)
    fp.write(f"\n=== Launching 5-Epoch Cont Eval {job.job_id} on GPUs {gpus} at {datetime.now().isoformat()} ===\n")
    job.proc = subprocess.Popen(cmd, cwd=cwd, env=env, stdout=fp, stderr=subprocess.STDOUT, start_new_session=True)


def write_cont_summary() -> None:
    REPORT_OUT_DIR.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {"updated_at": datetime.now().isoformat(), "models": {}}

    for exp_tag, goal_mode in EXPS_6.items():
        cname = cont_ckpt_name(exp_tag)
        tasks_res: dict[str, Any] = {}
        for tname in TASKS_10:
            parent = EVAL_RESULT_ROOT / tname / "OpenWAM" / "arx_x5" / f"0_ckpt_name={cname},action_type=ee"
            if not parent.exists():
                continue
            for rj in reversed(sorted(parent.glob("*/_result.json"))):
                try:
                    d = json.loads(rj.read_text(encoding="utf-8"))
                    if "success_rate" in d and len(d.get("details", {})) >= EVAL_EPISODES_PER_TASK - 2:
                        tasks_res[tname] = {
                            "sr_pct": round(100.0 * float(d.get("success_rate", 0.0)), 2),
                            "score": round(float(d.get("score", 0.0)), 2),
                            "num_episodes": len(d.get("details", {})),
                        }
                        break
                except Exception:
                    continue
        srs = [v["sr_pct"] for v in tasks_res.values()]
        scs = [v["score"] for v in tasks_res.values()]
        summary["models"][exp_tag] = {
            "exp_tag": exp_tag,
            "goal_mode": goal_mode,
            "completed_tasks": len(tasks_res),
            "mean_sr_pct": round(sum(srs) / len(srs), 2) if srs else None,
            "mean_score": round(sum(scs) / len(scs), 2) if scs else None,
            "tasks": tasks_res,
        }

    out_path = REPORT_OUT_DIR / "openwam_official5ep_summary.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")


def run_eval_batch(exp_tags: list[str], ckpt_dirs: dict[str, Path]) -> None:
    pending: list[ContEvalJob] = []
    for tag in exp_tags:
        gm = EXPS_6[tag]
        for tname in TASKS_10:
            job = ContEvalJob(
                job_id=f"cont5ep_eval_openwam_{tag}_{tname}",
                exp_tag=tag,
                goal_mode=gm,
                task_name=tname,
                ckpt_dir=ckpt_dirs[tag],
            )
            if job.find_result_json() is None:
                pending.append(job)

    running: list[ContEvalJob] = []
    total_batch = len(exp_tags) * len(TASKS_10)
    last_log = 0.0

    while pending or running:
        still: list[ContEvalJob] = []
        for ej in running:
            rc = ej.proc.poll() if ej.proc is not None else 1
            if rc is None:
                still.append(ej)
            elif rc == 0 and ej.find_result_json() is not None:
                rj = ej.find_result_json()
                sr_val = None
                if rj is not None:
                    try:
                        sr_val = json.loads(rj.read_text(encoding="utf-8")).get("success_rate")
                    except Exception:
                        pass
                log_line(f"[CONT-EVAL-DONE] {ej.job_id} (SR={sr_val})")
                write_cont_summary()
            elif ej.retries < 2:
                ej.retries += 1
                ej.proc = None
                log_line(f"[CONT-EVAL-RETRY] {ej.job_id} rc={rc}, retry {ej.retries}/2")
                pending.insert(0, ej)
            else:
                log_line(f"[CONT-EVAL-FAIL] {ej.job_id} failed after retries! Check {ej.log_path}")
        running = still

        if pending:
            claimed = {g for ej in running for g in ej.gpus} | query_external_busy_gpus()
            free_mib = query_gpu_free_mib()
            single_cands = [g for g in range(8) if g not in claimed and free_mib.get(g, 0) >= 54000]
            split_cands = [g for g in range(8) if g not in claimed and free_mib.get(g, 0) >= 34000]
            chosen: list[int] | None = None
            if single_cands:
                chosen = [single_cands[0]]
            elif len(split_cands) >= 2:
                chosen = split_cands[:2]

            if chosen is not None:
                nxt = pending.pop(0)
                launch_cont_eval_job(nxt, chosen)
                running.append(nxt)
                mode_s = "1-GPU co-located" if len(chosen) == 1 else "2-GPU split"
                log_line(f"[LAUNCH-CONT-EVAL] {nxt.job_id} -> GPU(s) {chosen} ({mode_s})")
                time.sleep(12.0)
                continue

        if time.time() - last_log >= 60.0:
            last_log = time.time()
            done_n = total_batch - len(pending) - len(running)
            log_line(
                f"Cont-5Ep Eval Batch Status ({','.join(exp_tags)}) | "
                f"Done: {done_n}/{total_batch}, Running: {len(running)}, Pending: {len(pending)}"
            )
        time.sleep(6.0)

    write_cont_summary()


def main() -> None:
    # 1. Wait passively on CPU until current Phase 2 evaluation completes 100%
    wait_for_phase2_completion()

    # 2. Archive step_1200 baseline metrics and figures before continuing
    snapshot_step1200_baseline()

    # 3. Execute Wave 1 & Wave 2 Official 5-Epoch Warm-Start Continuation + 10-Task Closed-Loop Eval
    ckpt_dirs: dict[str, Path] = {}
    port_idx = 0
    for w_idx, wave_tags in enumerate(WAVES, start=1):
        log_line(f"=== STARTING WAVE {w_idx}/{len(WAVES)} OFFICIAL 5-EPOCH WARM-START CONTINUATION: {wave_tags} ===")
        for tag in wave_tags:
            ckpt_dirs[tag] = train_one_openwam_official5ep(tag, port_offset=port_idx)
            port_idx += 1
            time.sleep(10.0)

        log_line(f"=== STARTING WAVE {w_idx}/{len(WAVES)} 10-TASK CLOSED-LOOP EVALUATION: {wave_tags} ===")
        run_eval_batch(wave_tags, ckpt_dirs)
        log_line(f"=== WAVE {w_idx}/{len(WAVES)} COMPLETE! Updated summary at {REPORT_OUT_DIR / 'openwam_official5ep_summary.json'} ===")

    log_line("=== ALL 6 OPENWAM OFFICIAL 5-EPOCH WARM-START CONTINUATION & 10-TASK EVALUATIONS 100% COMPLETE! ===")


if __name__ == "__main__":
    main()
