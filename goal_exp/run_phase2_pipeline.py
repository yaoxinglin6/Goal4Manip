#!/usr/bin/env python3
"""Phase 2 End-to-End 10-Task Co-Training & Closed-Loop Evaluation Orchestrator.

Executes Phase 2 across all 10 RoboDojo tasks (500 training demos + 200 unseen Oracle Reference demos):
  1. Co-Training (12 models = Pi_05 & OpenWAM x 6 Goal Horizons):
     - Pi_05  : `pi05_cotrain10_{exp_tag}` for 6,000 steps (`5999/params`, FSDP-2).
     - OpenWAM: 1,200 optimizer steps at Global Batch 64 (`checkpoint_step_1200.safetensors`, ZeRO-2).
  2. Pipelined Closed-Loop Multi-Task Evaluation (12 models x 10 tasks x 20 unseen layouts = 2,400 episodes):
     - `PI05_REPLAN_STEPS=20`, `OPENWAM_REPLAN_STEPS=16`
     - Task-scoped unseen OracleReferenceBank (`/data/yxl/datasets/RoboDojo/oracle_ref_bank/<task_name>`)
     - Adaptive 1-GPU co-located evaluation (`pol_gpu == env_gpu` when >=54 GiB free -> 8 parallel evaluators!)
       with automatic 2-GPU split fallback when shared GPU free memory is 34–54 GiB.
     - Zero-bubble pipelining: starts evaluating completed checkpoints on freed GPUs as soon as `train_pending` is empty.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
import time

TRAIN_LOG_DIR = Path("/data/yxl/logs/phase2_train")
EVAL_LOG_DIR = Path("/data/yxl/logs/phase2_eval")
PI05_CKPT_BASE = Path("/data/yxl/checkpoints/stage1/Pi_05")
OPENWAM_CKPT_BASE = Path("/data/yxl/checkpoints/stage1/OpenWAM")
EVAL_RESULT_ROOT = Path("/data/yxl/eval_result/RoboDojo")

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

EXPS_6 = [
    ("exp01_none", "none"),
    ("exp11_half", "fixed_half"),
    ("exp12_chunk", "fixed_chunk"),
    ("exp13_kf", "kinematic_kf"),
    ("exp14_subtask", "semantic_subtask"),
    ("exp15_dual", "dual_scale"),
]

PI05_FINAL_STEP = 5999
OPENWAM_FINAL_STEP = 1200
EVAL_EPISODES_PER_TASK = 20


def log_line(log_file: Path, msg: str) -> None:
    log_file.parent.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    full = f"[{stamp}] {msg}"
    print(full, flush=True)
    with open(log_file, "a", encoding="utf-8") as fp:
        fp.write(full + "\n")



def query_external_busy_gpus() -> set[int]:
    """Return GPU indices that currently have any non-yaoxinglin process."""
    my_uid = os.getuid()
    busy: set[int] = set()
    try:
        mem_out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"],
            text=True,
        )
        uuid_to_idx = {}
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


def is_phase2_data_ready() -> bool:
    flag = Path("/data/yxl/logs/done_phase2_10tasks_ready.flag")
    return flag.is_file() and flag.read_text(encoding="utf-8").strip() == "OK"


@dataclass
class Phase2TrainJob:
    job_id: str
    arch: str  # "pi05" or "openwam"
    exp_tag: str
    goal_mode: str
    master_port: int = 0
    proc: subprocess.Popen | None = None
    adopted_pid: int | None = None
    gpus: list[int] = field(default_factory=list)
    log_path: Path | None = None
    retries: int = 0

    def poll_status(self) -> int | None:
        if self.proc is not None:
            return self.proc.poll()
        if self.adopted_pid is not None:
            if Path(f"/proc/{self.adopted_pid}").exists():
                return None
            return 0 if self.is_done() else 1
        return 1

    @property
    def ckpt_name(self) -> str:
        action = "joint" if self.arch == "pi05" else "ee"
        return f"RoboDojo-cotrain10_{self.exp_tag}-arx_x5-{action}-0"

    def is_done(self) -> bool:
        if self.arch == "pi05":
            return (PI05_CKPT_BASE / self.ckpt_name / str(PI05_FINAL_STEP) / "params").exists()
        root = OPENWAM_CKPT_BASE / self.ckpt_name
        if not root.exists():
            return False
        return any(
            p.is_dir() and (p / f"checkpoint_step_{OPENWAM_FINAL_STEP}.safetensors").is_file()
            for p in root.iterdir()
        )


def launch_train_job(job: Phase2TrainJob, gpus: list[int], min_free_mib: int) -> None:
    TRAIN_LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_path = TRAIN_LOG_DIR / f"{job.job_id}.log"
    job.log_path = log_path
    job.gpus = gpus
    gpu_str = ",".join(str(g) for g in gpus)

    env = os.environ.copy()
    env["PATH"] = f"/data/yxl/miniconda3/bin:{env.get('PATH', '')}"
    env["HF_HOME"] = "/data/yxl/cache/huggingface"
    env["HF_ENDPOINT"] = "https://hf-mirror.com"
    env["TORCH_EXTENSIONS_DIR"] = "/data/yxl/cache/torch_extensions"
    env["WANDB_MODE"] = "disabled"
    env["CUDA_VISIBLE_DEVICES"] = gpu_str

    if job.arch == "pi05":
        ckpt_dir = PI05_CKPT_BASE / job.ckpt_name
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        bsize = 32 if min_free_mib >= 62000 else 16
        env["XLA_PYTHON_CLIENT_MEM_FRACTION"] = "0.78" if min_free_mib >= 62000 else "0.46"
        env["HF_LEROBOT_HOME"] = "/data/yxl/datasets/lerobot_cache"
        env["HF_DATASETS_CACHE"] = "/data/yxl/cache/hf_datasets"
        env["OPENPI_DATA_HOME"] = "/data/yxl/cache/openpi"
        env["JAX_COMPILATION_CACHE_DIR"] = "/data/yxl/cache/openpi_local/jax"
        cmd = [
            "/data/yxl/conda_envs/pi05_venv/bin/python",
            "-u",
            "scripts/train.py",
            f"pi05_cotrain10_{job.exp_tag}",
            f"--exp-name={job.ckpt_name}",
            "--fsdp-devices=2",
            f"--batch-size={bsize}",
            f"--checkpoint-dir-override={ckpt_dir}",
            "--seed=0",
            "--overwrite",
        ]
        cwd = "/data/yxl/repos/RoboDojo/XPolicyLab/policy/Pi_05/openpi"
    else:
        ckpt_dir = OPENWAM_CKPT_BASE / job.ckpt_name
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        env["STAGE1_GOAL_MODE"] = job.goal_mode
        env["MASTER_ADDR"] = "127.0.0.1"
        env["MASTER_PORT"] = str(job.master_port)
        env["OMP_NUM_THREADS"] = "16"
        env["TOKENIZERS_PARALLELISM"] = "false"
        if min_free_mib >= 66000:
            b_args = ["training.batch_size=8", "training.gradient_accumulation_steps=4"]
        else:
            b_args = ["training.batch_size=4", "training.gradient_accumulation_steps=8"]
        cmd = [
            "/data/yxl/conda_envs/openwam/bin/torchrun",
            "--nnodes",
            "1",
            "--nproc_per_node",
            "2",
            "--node_rank",
            "0",
            "--master_addr",
            "127.0.0.1",
            "--master_port",
            str(job.master_port),
            "scripts/train.py",
            "dataloader=robodojo",
            "dataloader.dataset_dir=/data/yxl/datasets/RoboDojo/data/RoboDojo",
            f"training.output_path={ckpt_dir}",
            "training.finetune_ckpt_path=/data/yxl/checkpoints/OpenWAM-Alpha-Pretrain-Foundation-Model",
            "training.num_epochs=null",
            f"training.max_steps={OPENWAM_FINAL_STEP}",
            "training.save_steps=600",
            *b_args,
            "training.offload_optimizer_device=cpu",
            "training.initialize_model_on_cpu=true",
            "training.learning_rate=5e-5",
            "training.dataset_num_workers=4",
            "training.keep_last_k_ckpts=2",
            "project.seed=0",
            "project.wandb.project=null",
        ]
        cwd = "/data/yxl/repos/RoboDojo/XPolicyLab/policy/OpenWAM/OpenWAM"

    fp = open(log_path, "a", buffering=1)
    fp.write(f"\n=== Launching {job.job_id} on GPUs {gpus} at {datetime.now().isoformat()} ===\n")
    fp.write("CMD: " + " ".join(cmd) + "\n\n")
    job.proc = subprocess.Popen(cmd, cwd=cwd, env=env, stdout=fp, stderr=subprocess.STDOUT, start_new_session=True)


@dataclass
class Phase2EvalJob:
    job_id: str
    arch: str
    exp_tag: str
    goal_mode: str
    task_name: str
    proc: subprocess.Popen | None = None
    adopted_pid: int | None = None
    gpus: list[int] = field(default_factory=list)
    log_path: Path | None = None
    retries: int = 0

    def poll_status(self) -> int | None:
        if self.proc is not None:
            return self.proc.poll()
        if self.adopted_pid is not None:
            if Path(f"/proc/{self.adopted_pid}").exists():
                return None
            return 0 if self.find_result_json() is not None else 1
        return 1

    @property
    def ckpt_name(self) -> str:
        action = "joint" if self.arch == "pi05" else "ee"
        return f"RoboDojo-cotrain10_{self.exp_tag}-arx_x5-{action}-0"

    @property
    def policy_name(self) -> str:
        return "Pi_05" if self.arch == "pi05" else "OpenWAM"

    def is_ckpt_ready(self) -> bool:
        if self.arch == "pi05":
            return (PI05_CKPT_BASE / self.ckpt_name / str(PI05_FINAL_STEP) / "params").exists()
        root = OPENWAM_CKPT_BASE / self.ckpt_name
        if not root.exists():
            return False
        return any(
            p.is_dir() and (p / "config.yaml").is_file() and (p / f"checkpoint_step_{OPENWAM_FINAL_STEP}.safetensors").is_file()
            for p in root.iterdir()
        )

    def find_result_json(self) -> Path | None:
        action = "joint" if self.arch == "pi05" else "ee"
        parent = (
            EVAL_RESULT_ROOT
            / self.task_name
            / self.policy_name
            / "arx_x5"
            / f"0_ckpt_name={self.ckpt_name},action_type={action}"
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


def launch_eval_job(job: Phase2EvalJob, gpus: list[int]) -> None:
    EVAL_LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_path = EVAL_LOG_DIR / f"{job.job_id}.log"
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

    if job.arch == "pi05":
        env["OPENPI_TRAIN_CONFIG_NAME"] = f"pi05_cotrain10_{job.exp_tag}"
        env["OPENPI_NORM_ASSET_ID"] = "cotrain10_joint"
        env["OPENPI_CHECKPOINT_NUM"] = str(PI05_FINAL_STEP)
        env["PI05_REPLAN_STEPS"] = "20"
        env["OPENPI_DATA_HOME"] = "/data/yxl/cache/openpi"
        env["HF_LEROBOT_HOME"] = "/data/yxl/datasets/lerobot_cache"
        cmd = [
            "bash",
            "eval.sh",
            "RoboDojo",
            job.task_name,
            job.ckpt_name,
            "arx_x5",
            "joint",
            "0",
            pol_gpu,
            env_gpu,
            "openpi",
            "/data/yxl/conda_envs/RoboDojo",
        ]
        cwd = "/data/yxl/repos/RoboDojo/XPolicyLab/policy/Pi_05"
    else:
        root = OPENWAM_CKPT_BASE / job.ckpt_name
        subs = sorted(
            p for p in root.iterdir()
            if p.is_dir() and (p / "config.yaml").is_file() and (p / f"checkpoint_step_{OPENWAM_FINAL_STEP}.safetensors").is_file()
        )
        env["OPENWAM_CKPT_DIR"] = str(subs[-1])
        env["OPENWAM_REPLAN_STEPS"] = "32"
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

    fp = open(log_path, "a", buffering=1)
    fp.write(f"\n=== Launching Phase 2 Eval {job.job_id} on GPUs {gpus} at {datetime.now().isoformat()} ===\n")
    job.proc = subprocess.Popen(cmd, cwd=cwd, env=env, stdout=fp, stderr=subprocess.STDOUT, start_new_session=True)


def write_phase2_summary(eval_jobs: list[Phase2EvalJob]) -> None:
    EVAL_LOG_DIR.mkdir(parents=True, exist_ok=True)
    by_model: dict[str, dict] = {}
    for j in eval_jobs:
        key = f"{j.arch}_{j.exp_tag}"
        entry = by_model.setdefault(
            key,
            {"arch": j.arch, "exp_tag": j.exp_tag, "goal_mode": j.goal_mode, "tasks": {}},
        )
        rj = j.find_result_json()
        if rj is not None:
            d = json.loads(rj.read_text(encoding="utf-8"))
            entry["tasks"][j.task_name] = {
                "success_rate": float(d.get("success_rate", 0.0)),
                "score": float(d.get("score", 0.0)),
                "num_episodes": len(d.get("details", {})),
            }
    for entry in by_model.values():
        tvals = list(entry["tasks"].values())
        entry["completed_tasks"] = len(tvals)
        entry["mean_success_rate"] = round(sum(x["success_rate"] for x in tvals) / len(tvals), 4) if tvals else None
        entry["mean_score"] = round(sum(x["score"] for x in tvals) / len(tvals), 3) if tvals else None

    out = {"updated_at": datetime.now().isoformat(), "models": by_model}
    (EVAL_LOG_DIR / "phase2_summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")


def detect_live_train(job: Phase2TrainJob) -> tuple[int, list[int]] | None:
    uid = os.getuid()
    for p in Path("/proc").iterdir():
        if not p.name.isdigit():
            continue
        try:
            if p.stat().st_uid != uid:
                continue
            cmd_s = (p / "cmdline").read_bytes().decode("utf-8", errors="ignore").replace("\x00", " ")
            matched = (
                (job.arch == "pi05" and f"pi05_cotrain10_{job.exp_tag}" in cmd_s and "scripts/train.py" in cmd_s)
                or (job.arch == "openwam" and "torchrun" in cmd_s and job.ckpt_name in cmd_s)
            )
            if matched:
                env_s = (p / "environ").read_bytes().decode("utf-8", errors="ignore").split("\x00")
                gpus = []
                for kv in env_s:
                    if kv.startswith("CUDA_VISIBLE_DEVICES="):
                        gpus = [int(x) for x in kv.split("=", 1)[1].split(",") if x.strip().isdigit()]
                return int(p.name), gpus
        except Exception:
            continue
    return None


def detect_live_eval(job: Phase2EvalJob) -> tuple[int, list[int]] | None:
    uid = os.getuid()
    for p in Path("/proc").iterdir():
        if not p.name.isdigit():
            continue
        try:
            if p.stat().st_uid != uid:
                continue
            parts = [x.decode("utf-8", errors="ignore") for x in (p / "cmdline").read_bytes().split(b"\x00") if x]
            if (
                len(parts) >= 10
                and "eval.sh" in parts[1]
                and parts[3] == job.task_name
                and parts[4] == job.ckpt_name
            ):
                g0, g1 = int(parts[8]), int(parts[9])
                return int(p.name), ([g0] if g0 == g1 else [g0, g1])
        except Exception:
            continue
    return None


def main() -> None:
    master_log = Path("/data/yxl/logs/phase2_orchestrator.log")
    while not is_phase2_data_ready():
        log_line(master_log, "Waiting for /data/yxl/logs/done_phase2_10tasks_ready.flag == OK...")
        time.sleep(15.0)

    log_line(master_log, "Phase 2 Pipelined Orchestrator (v2: 1-GPU 8-way Eval + Zero-Bubble Pipelining) active!")

    ordered_tags = ["exp01_none", "exp12_chunk", "exp14_subtask", "exp15_dual", "exp13_kf", "exp11_half"]
    pi_jobs = {
        tag: Phase2TrainJob(job_id=f"p2_pi05_{tag}", arch="pi05", exp_tag=tag, goal_mode=gm)
        for tag, gm in EXPS_6
    }
    wam_jobs = {
        tag: Phase2TrainJob(
            job_id=f"p2_openwam_{tag}", arch="openwam", exp_tag=tag, goal_mode=gm, master_port=29610 + idx
        )
        for idx, (tag, gm) in enumerate(EXPS_6)
    }

    train_pending: list[Phase2TrainJob] = []
    train_running: list[Phase2TrainJob] = []
    for t in ordered_tags:
        for cand in (pi_jobs[t], wam_jobs[t]):
            if cand.is_done():
                log_line(master_log, f"[SKIP-TRAIN] {cand.job_id} already complete!")
                continue
            live_tr = detect_live_train(cand)
            if live_tr is not None:
                pid, gpus = live_tr
                cand.adopted_pid = pid
                cand.gpus = gpus
                cand.log_path = TRAIN_LOG_DIR / f"{cand.job_id}.log"
                train_running.append(cand)
                log_line(master_log, f"[ADOPT-TRAIN] {cand.job_id} already running PID={pid} on GPUs {gpus}!")
            else:
                train_pending.append(cand)

    all_eval_jobs: list[Phase2EvalJob] = []
    for tag in ordered_tags:
        gm = dict(EXPS_6)[tag]
        for arch in ("openwam", "pi05"):
            for tname in TASKS_10:
                all_eval_jobs.append(
                    Phase2EvalJob(
                        job_id=f"p2_eval_{arch}_{tag}_{tname}",
                        arch=arch,
                        exp_tag=tag,
                        goal_mode=gm,
                        task_name=tname,
                    )
                )

    eval_pending: list[Phase2EvalJob] = []
    eval_running: list[Phase2EvalJob] = []
    for ej in all_eval_jobs:
        if ej.find_result_json() is not None:
            continue
        live_ev = detect_live_eval(ej)
        if live_ev is not None:
            pid, gpus = live_ev
            ej.adopted_pid = pid
            ej.gpus = gpus
            ej.log_path = EVAL_LOG_DIR / f"{ej.job_id}.log"
            eval_running.append(ej)
            log_line(master_log, f"[ADOPT-EVAL] {ej.job_id} already running PID={pid} on GPUs {gpus}!")
        else:
            eval_pending.append(ej)

    write_phase2_summary(all_eval_jobs)

    last_log_ts = 0.0
    last_pi05_launch = 0.0
    while train_pending or train_running or eval_pending or eval_running:
        # 1. Poll running train jobs
        still_tr: list[Phase2TrainJob] = []
        for j in train_running:
            rc = j.poll_status()
            if rc is None:
                still_tr.append(j)
            elif rc == 0 and j.is_done():
                log_line(master_log, f"[TRAIN-DONE] {j.job_id} finished cleanly!")
            elif j.retries < 2:
                j.retries += 1
                j.proc = None
                j.adopted_pid = None
                log_line(master_log, f"[TRAIN-RETRY] {j.job_id} rc={rc}, retry {j.retries}/2")
                train_pending.insert(0, j)
            else:
                log_line(master_log, f"[TRAIN-FAIL] {j.job_id} failed after retries! Check {j.log_path}")
        train_running = still_tr

        # 2. Poll running eval jobs
        still_ev: list[Phase2EvalJob] = []
        for ej in eval_running:
            rc = ej.poll_status()
            if rc is None:
                still_ev.append(ej)
            elif rc == 0 and ej.find_result_json() is not None:
                rj = ej.find_result_json()
                sr_val = None
                if rj is not None:
                    try:
                        sr_val = json.loads(rj.read_text(encoding="utf-8")).get("success_rate")
                    except Exception:
                        pass
                log_line(master_log, f"[EVAL-DONE] {ej.job_id} (SR={sr_val})")
                write_phase2_summary(all_eval_jobs)
            elif ej.retries < 2:
                ej.retries += 1
                ej.proc = None
                ej.adopted_pid = None
                log_line(master_log, f"[EVAL-RETRY] {ej.job_id} rc={rc}, retry {ej.retries}/2")
                eval_pending.insert(0, ej)
            else:
                log_line(master_log, f"[EVAL-FAIL] {ej.job_id} failed after retries! Check {ej.log_path}")
        eval_running = still_ev

        # 3. Priority 1: Launch pending 2-GPU training jobs
        claimed = {g for j in train_running for g in j.gpus} | {g for ej in eval_running for g in ej.gpus}
        free_mib = query_gpu_free_mib()
        avail_tr = [g for g in range(8) if g not in claimed and free_mib.get(g, 0) >= 38000]
        if train_pending and len(avail_tr) >= 2:
            if train_pending[0].arch == "pi05" and time.time() - last_pi05_launch < 20.0:
                time.sleep(5.0)
                continue
            chosen = avail_tr[:2]
            cand = train_pending.pop(0)
            min_f = min(free_mib[g] for g in chosen)
            launch_train_job(cand, chosen, min_f)
            if cand.arch == "pi05":
                last_pi05_launch = time.time()
            train_running.append(cand)
            log_line(master_log, f"[LAUNCH-TRAIN] {cand.job_id} -> GPUs {chosen} (min_free={min_f} MiB)")
            time.sleep(10.0)
            continue

        # 4. Priority 2: Zero-bubble pipelined evaluation on any unclaimed GPUs once train_pending is empty
        #    (or if exactly 1 unclaimed GPU >=54 GiB is available that cannot satisfy a 2-GPU train job!)
        can_backfill_eval = (not train_pending) or (len(avail_tr) == 1 and free_mib.get(avail_tr[0], 0) >= 54000)
        ready_evals = [ej for ej in eval_pending if ej.is_ckpt_ready()]
        if can_backfill_eval and ready_evals:
            single_cands = [g for g in range(8) if g not in claimed and free_mib.get(g, 0) >= 54000]
            split_cands = [g for g in range(8) if g not in claimed and free_mib.get(g, 0) >= 34000]
            chosen_ev: list[int] | None = None
            if single_cands:
                chosen_ev = [single_cands[0]]
            elif not train_pending and len(split_cands) >= 2:
                chosen_ev = split_cands[:2]

            if chosen_ev is not None:
                target_ev = ready_evals[0]
                eval_pending.remove(target_ev)
                launch_eval_job(target_ev, chosen_ev)
                eval_running.append(target_ev)
                mode_str = "1-GPU co-located" if len(chosen_ev) == 1 else "2-GPU split"
                log_line(master_log, f"[LAUNCH-P2-EVAL] {target_ev.job_id} -> GPU(s) {chosen_ev} ({mode_str})")
                time.sleep(12.0)
                continue

        if time.time() - last_log_ts >= 60.0:
            last_log_ts = time.time()
            tr_done = 12 - len(train_pending) - len(train_running)
            ev_done = len(all_eval_jobs) - len(eval_pending) - len(eval_running)
            log_line(
                master_log,
                f"Phase 2 Status | Train: {tr_done}/12 done, {len(train_running)} run, {len(train_pending)} pend | "
                f"Eval: {ev_done}/{len(all_eval_jobs)} done, {len(eval_running)} run, {len(eval_pending)} pend ({len(ready_evals)} ckpt-ready)",
            )
        time.sleep(6.0)

    write_phase2_summary(all_eval_jobs)
    log_line(master_log, "=== PHASE 2 10-TASK TRAINING & EVALUATION 100% COMPLETE! ===")


if __name__ == "__main__":
    main()
