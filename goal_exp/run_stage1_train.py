#!/usr/bin/env python3
"""Stage 1 Parallel Training Orchestrator (12 Models = 6 Horizons x 2 Architectures).

Schedules 6 OpenWAM (2-GPU ZeRO-2 + CPU optimizer offload, <=32 GiB/GPU) and
6 Pi_05 (2-GPU FSDP-2, <=36.8 GiB/GPU) training jobs dynamically across the 8
A800-80GB GPUs on a800-1, peacefully coexisting with shared-GPU workloads and
saving all checkpoints & logs strictly inside /data/yxl/.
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


LOG_DIR = Path("/data/yxl/logs/stage1_train")
PI05_CKPT_BASE = Path("/data/yxl/checkpoints/stage1/Pi_05")
OPENWAM_CKPT_BASE = Path("/data/yxl/checkpoints/stage1/OpenWAM")

PREFERRED_GPUS = [0, 1, 2, 3, 4, 5, 6, 7]


@dataclass
class TrainJob:
    job_id: str
    arch: str  # "openwam" or "pi05"
    exp_tag: str
    goal_mode: str
    num_gpus: int = 2
    master_port: int = 0
    proc: subprocess.Popen | None = None
    adopted_pid: int | None = None
    gpus: list[int] = field(default_factory=list)
    log_path: Path | None = None
    start_time: float = 0.0
    retries: int = 0

    def poll_status(self) -> int | None:
        if self.proc is not None:
            return self.proc.poll()
        if self.adopted_pid is not None:
            if Path(f"/proc/{self.adopted_pid}").exists():
                return None
            return 0 if self.is_already_done() else 1
        return 1

    def is_already_done(self) -> bool:
        if self.arch == "pi05":
            ckpt_dir = PI05_CKPT_BASE / f"RoboDojo-{self.exp_tag}-arx_x5-joint-0" / "1999" / "params"
            return ckpt_dir.exists()
        else:
            run_root = OPENWAM_CKPT_BASE / f"RoboDojo-{self.exp_tag}-arx_x5-ee-0"
            if not run_root.exists():
                return False
            for sub in sorted(run_root.iterdir()):
                if sub.is_dir() and (sub / "checkpoint_step_500.safetensors").is_file():
                    return True
            return False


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


def build_job_queue() -> list[TrainJob]:
    exps = [
        ("exp01_none", "none"),
        ("exp11_half", "fixed_half"),
        ("exp12_chunk", "fixed_chunk"),
        ("exp13_kf", "kinematic_kf"),
        ("exp14_subtask", "semantic_subtask"),
        ("exp15_dual", "dual_scale"),
    ]
    openwam_jobs = {
        tag: TrainJob(
            job_id=f"openwam_{tag}",
            arch="openwam",
            exp_tag=tag,
            goal_mode=gmode,
            num_gpus=2,
            master_port=29510 + idx,
        )
        for idx, (tag, gmode) in enumerate(exps)
    }
    pi05_jobs = {
        tag: TrainJob(
            job_id=f"pi05_{tag}",
            arch="pi05",
            exp_tag=tag,
            goal_mode=gmode,
            num_gpus=2,
        )
        for tag, gmode in exps
    }

    # Interleave Pi_05 and OpenWAM across 3 waves of 4x2-GPU = 8 GPUs:
    # Wave 1: baseline + dual_scale for BOTH architectures
    # Wave 2: kinematic_kf + semantic_subtask for BOTH architectures
    # Wave 3: fixed_half + fixed_chunk for BOTH architectures
    ordered: list[TrainJob] = [
        pi05_jobs["exp01_none"],
        openwam_jobs["exp01_none"],
        pi05_jobs["exp15_dual"],
        openwam_jobs["exp15_dual"],
        pi05_jobs["exp13_kf"],
        openwam_jobs["exp13_kf"],
        pi05_jobs["exp14_subtask"],
        openwam_jobs["exp14_subtask"],
        pi05_jobs["exp11_half"],
        openwam_jobs["exp11_half"],
        pi05_jobs["exp12_chunk"],
        openwam_jobs["exp12_chunk"],
    ]
    return ordered


def launch_job(job: TrainJob, gpus: list[int], min_free_mib: int = 40000) -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_path = LOG_DIR / f"{job.job_id}.log"
    job.log_path = log_path
    job.gpus = gpus
    job.start_time = time.time()

    env = os.environ.copy()
    env["PATH"] = f"/data/yxl/miniconda3/bin:{env.get('PATH', '')}"
    env["HF_HOME"] = "/data/yxl/cache/huggingface"
    env["HF_ENDPOINT"] = "https://hf-mirror.com"
    env["TORCH_EXTENSIONS_DIR"] = "/data/yxl/cache/torch_extensions"
    env["WANDB_MODE"] = "disabled"
    gpu_str = ",".join(str(g) for g in gpus)

    if job.arch == "pi05":
        ckpt_dir = PI05_CKPT_BASE / f"RoboDojo-{job.exp_tag}-arx_x5-joint-0"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        env["CUDA_VISIBLE_DEVICES"] = gpu_str
        env["XLA_PYTHON_CLIENT_MEM_FRACTION"] = "0.75" if min_free_mib >= 68000 else "0.42"
        env["HF_LEROBOT_HOME"] = "/data/yxl/datasets/lerobot_cache"
        env["HF_DATASETS_CACHE"] = "/data/yxl/cache/hf_datasets"
        env["OPENPI_DATA_HOME"] = "/data/yxl/cache/openpi"
        env["JAX_COMPILATION_CACHE_DIR"] = "/data/yxl/cache/openpi_local/jax"
        cmd = [
            "/data/yxl/conda_envs/pi05_venv/bin/python",
            "-u",
            "scripts/train.py",
            f"pi05_swap_blocks_{job.exp_tag}",
            f"--exp-name=RoboDojo-{job.exp_tag}-arx_x5-joint-0",
            "--fsdp-devices=2",
            f"--checkpoint-dir-override={ckpt_dir}",
            "--seed=0",
            "--overwrite",
        ]
        cwd = "/data/yxl/repos/RoboDojo/XPolicyLab/policy/Pi_05/openpi"
    else:
        ckpt_dir = OPENWAM_CKPT_BASE / f"RoboDojo-{job.exp_tag}-arx_x5-ee-0"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        env["CUDA_VISIBLE_DEVICES"] = gpu_str
        env["STAGE1_GOAL_MODE"] = job.goal_mode
        env["MASTER_ADDR"] = "127.0.0.1"
        env["MASTER_PORT"] = str(job.master_port)
        env["OMP_NUM_THREADS"] = "16"
        env["TOKENIZERS_PARALLELISM"] = "false"
        # Adaptive VRAM mode (mathematically identical global batch_size=16!)
        if min_free_mib >= 68000:
            mem_args = [
                "training.batch_size=8",
                "training.gradient_accumulation_steps=1",
                "training.offload_optimizer_device=cpu",
                "training.initialize_model_on_cpu=true",
            ]
        elif min_free_mib >= 46000:
            mem_args = [
                "training.batch_size=4",
                "training.gradient_accumulation_steps=2",
                "training.offload_optimizer_device=cpu",
                "training.initialize_model_on_cpu=true",
            ]
        else:
            mem_args = [
                "training.batch_size=2",
                "training.gradient_accumulation_steps=4",
                "training.offload_optimizer_device=cpu",
                "training.initialize_model_on_cpu=true",
            ]
        cmd = [
            "/data/yxl/conda_envs/openwam/bin/torchrun",
            "--nnodes",
            "1",
            "--nproc_per_node",
            str(job.num_gpus),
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
            "training.max_steps=500",
            "training.save_steps=500",
            *mem_args,
            "training.learning_rate=5e-5",
            "training.dataset_num_workers=4",
            "training.keep_last_k_ckpts=1",
            "project.seed=0",
            "project.wandb.project=null",
        ]
        cwd = "/data/yxl/repos/RoboDojo/XPolicyLab/policy/OpenWAM/OpenWAM"

    log_fp = open(log_path, "a", buffering=1)
    log_fp.write(f"\n=== Launching {job.job_id} on GPUs {gpu_str} at {datetime.now().isoformat()} ===\n")
    log_fp.write("CMD: " + " ".join(cmd) + "\n\n")
    job.proc = subprocess.Popen(cmd, cwd=cwd, env=env, stdout=log_fp, stderr=subprocess.STDOUT)


def tail_progress(log_path: Path | None) -> str:
    if log_path is None or not log_path.exists():
        return "starting"
    try:
        data = log_path.read_bytes()[-4096:].decode("utf-8", errors="ignore")
        lines = [ln.strip() for ln in data.replace("\r", "\n").splitlines() if ln.strip()]
        for ln in reversed(lines):
            if any(k in ln for k in ("Step ", "it/s", "s/it", "loss", "Restoring", "finetune", "checkpoint")):
                return ln[:110]
        return lines[-1][:110] if lines else "running"
    except Exception:
        return "running"


def detect_live_job(job: TrainJob) -> tuple[int, list[int]] | None:
    uid = os.getuid()
    for p in Path("/proc").iterdir():
        if not p.name.isdigit():
            continue
        try:
            if p.stat().st_uid != uid:
                continue
            cmd = (p / "cmdline").read_bytes().replace(b"\x00", b" ").decode("utf-8", errors="ignore")
            matched = False
            if job.arch == "pi05" and "scripts/train.py" in cmd and f"pi05_swap_blocks_{job.exp_tag}" in cmd:
                matched = True
            elif job.arch == "openwam" and "torchrun" in cmd and f"RoboDojo-{job.exp_tag}-arx_x5-ee-0" in cmd:
                matched = True
            if not matched:
                continue
            env_raw = (p / "environ").read_bytes().split(b"\x00")
            gpus: list[int] = []
            for kv in env_raw:
                if kv.startswith(b"CUDA_VISIBLE_DEVICES="):
                    val = kv.split(b"=", 1)[1].decode("utf-8", errors="ignore").strip()
                    gpus = [int(x) for x in val.split(",") if x.strip().isdigit()]
                    break
            return int(p.name), gpus
        except Exception:
            continue
    return None


def main() -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    orch_log = LOG_DIR / "orchestrator.log"

    def log_msg(msg: str) -> None:
        stamp = datetime.now().strftime("%H:%M:%S")
        full = f"[{stamp}] {msg}"
        print(full, flush=True)
        with open(orch_log, "a", encoding="utf-8") as fp:
            fp.write(full + "\n")

    all_jobs = build_job_queue()
    pending: list[TrainJob] = []
    completed: list[str] = []
    failed: list[str] = []
    running: list[TrainJob] = []

    for j in all_jobs:
        if j.is_already_done():
            log_msg(f"[SKIP-DONE] {j.job_id} checkpoint already exists!")
            completed.append(j.job_id)
            continue
        live = detect_live_job(j)
        if live is not None:
            pid, gpus = live
            j.adopted_pid = pid
            j.gpus = gpus
            j.log_path = LOG_DIR / f"{j.job_id}.log"
            j.start_time = j.log_path.stat().st_mtime if j.log_path.exists() else time.time()
            running.append(j)
            log_msg(f"[ADOPT] {j.job_id} already running as PID={pid} on GPUs {gpus}!")
        else:
            pending.append(j)

    log_msg(
        f"Stage 1 Orchestrator initialized: {len(completed)} done, {len(running)} adopted-running, {len(pending)} pending."
    )

    last_pi05_launch = 0.0
    last_status_time = 0.0

    while pending or running:
        still_running: list[TrainJob] = []
        for j in running:
            rc = j.poll_status()
            if rc is None:
                still_running.append(j)
            else:
                elapsed_min = (time.time() - j.start_time) / 60.0
                if rc == 0 and j.is_already_done():
                    log_msg(f"[DONE] {j.job_id} finished (GPUs {j.gpus} released)!")
                    completed.append(j.job_id)
                elif j.retries < 3:
                    j.retries += 1
                    j.proc = None
                    j.adopted_pid = None
                    log_msg(f"[RETRY] {j.job_id} exited rc={rc}; re-queueing ({j.retries}/3)!")
                    pending.insert(0, j)
                else:
                    log_msg(f"[FAIL] {j.job_id} exited rc={rc} after retry! Check {j.log_path}")
                    failed.append(j.job_id)
        running = still_running

        claimed = {g for j in running for g in j.gpus}
        free_mib = query_gpu_free_mib()
        # Sort unclaimed GPUs by highest free memory first
        unclaimed = sorted(
            [g for g in PREFERRED_GPUS if g not in claimed],
            key=lambda g: free_mib.get(g, 0),
            reverse=True,
        )
        avail_for_openwam = [g for g in unclaimed if free_mib.get(g, 0) >= 40000]
        avail_for_pi05 = [g for g in unclaimed if free_mib.get(g, 0) >= 41000]

        launched_any = False
        for cand in list(pending):
            if cand.arch == "openwam" and len(avail_for_openwam) >= 2:
                chosen = sorted(avail_for_openwam[:2])
                min_free = min(free_mib.get(g, 0) for g in chosen)
                pending.remove(cand)
                launch_job(cand, chosen, min_free_mib=min_free)
                running.append(cand)
                log_msg(f"[LAUNCH] {cand.job_id} (mode={cand.goal_mode}) -> GPUs {chosen} (min_free={min_free} MiB)")
                launched_any = True
                time.sleep(3.0)
                break
            elif cand.arch == "pi05" and len(avail_for_pi05) >= 2:
                if time.time() - last_pi05_launch < 20.0:
                    continue
                chosen = sorted(avail_for_pi05[:2])
                min_free = min(free_mib.get(g, 0) for g in chosen)
                pending.remove(cand)
                launch_job(cand, chosen, min_free_mib=min_free)
                running.append(cand)
                last_pi05_launch = time.time()
                log_msg(f"[LAUNCH] {cand.job_id} (mode={cand.goal_mode}) -> GPUs {chosen} (min_free={min_free} MiB)")
                launched_any = True
                time.sleep(2.0)
                break

        if not launched_any:
            now = time.time()
            if now - last_status_time >= 45.0:
                last_status_time = now
                log_msg(
                    f"=== Progress: {len(completed)}/12 done | {len(running)} running | {len(pending)} pending | {len(failed)} failed ==="
                )
                for rj in running:
                    mins = (now - rj.start_time) / 60.0
                    log_msg(f"  * {rj.job_id:<18} GPUs={str(rj.gpus):<8} ({mins:4.1f}m): {tail_progress(rj.log_path)}")
            time.sleep(5.0)

    summary = {
        "finished_at": datetime.now().isoformat(),
        "completed": completed,
        "failed": failed,
        "all_passed": len(completed) == 12 and len(failed) == 0,
    }
    (LOG_DIR / "ALL_DONE.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    log_msg(f"ALL STAGE 1 TRAINING FINISHED: {json.dumps(summary)}")
    sys.exit(0 if summary["all_passed"] else 1)


if __name__ == "__main__":
    main()
