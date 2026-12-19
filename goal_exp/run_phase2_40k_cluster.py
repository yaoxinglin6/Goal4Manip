#!/usr/bin/env python3
"""Dual-Node Shared-NFS 40,000-Step (Warm-Start 20k -> 40k) 10-Task Co-Training & Closed-Loop Evaluation Orchestrator.

Runs simultaneously on `pku04` (`a100-4`, 8 x A100-SXM4-80GB) and `a800` (`a800-1`, 8 x A800-SXM4-80GB)
against the shared `/data/yxl` NFS filesystem with zero duplicate work and zero cache collisions:

  1. 20,000-Step 10-Task Co-Training (12 models = 6 Pi_05 VLA + 6 OpenWAM WAM):
     - Pi_05  : `pi05_cotrain10_20k_{exp_tag}`, 20,000 steps (`19999/params`), Global Batch 32 (2 GPUs, FSDP-2),
                full 20k cosine decay (`warmup=1000`, `3.5e-5 -> 3.5e-6`).
     - OpenWAM: 20,000 genuine AdamW optimizer steps (`checkpoint_step_20000.safetensors`), Global Batch 32
                (4 GPUs x `batch_size=8`, `gradient_accumulation_steps=1`, pure-GPU ZeRO-2 with
                `offload_optimizer_device=none`), full 20k cosine decay (`warmup_ratio=0.05`, `lr=7.5e-5`).
  2. Automatic 10-Task Closed-Loop Simulation Evaluation (12 models x 10 tasks x 20 unseen layouts = 2,400 episodes):
     - `PI05_REPLAN_STEPS=20`, `OPENPI_CHECKPOINT_NUM=19999`
     - `OPENWAM_REPLAN_STEPS=16`, `checkpoint_step_20000.safetensors`
     - Zero-leakage task-scoped `OracleReferenceBank` (`/data/yxl/datasets/RoboDojo/oracle_ref_bank/<task>`)
     - 1-GPU co-located evaluation (`pol_gpu == env_gpu` when >=54 GiB free -> up to 8 evaluators/node).
  3. Multi-Node Coordination & Shared-Cluster Courtesy:
     - NFSv4 `fcntl.flock` + heartbeat JSON claims under `/data/yxl/logs/phase2_20k/claims/`.
     - Hostname-isolated caches (`/data/yxl/cache/{torch_ext,jax,triton,inductor}_<node>`).
     - Strict `query_external_busy_gpus()` check with idle-grace confirmation so external users' GPUs
       are never shared or disturbed.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import socket
import subprocess
import time
from typing import Iterator

BASE_LOG_DIR = Path("/data/yxl/logs/phase2_40k")
TRAIN_LOG_DIR = BASE_LOG_DIR / "train"
EVAL_LOG_DIR = BASE_LOG_DIR / "eval"
CLAIMS_DIR = BASE_LOG_DIR / "claims"
SUMMARY_JSON = BASE_LOG_DIR / "phase2_40k_summary.json"

PI05_CKPT_BASE = Path("/data/yxl/checkpoints/stage1/Pi_05")
OPENWAM_CKPT_BASE = Path("/data/yxl/checkpoints/stage1/OpenWAM")
EVAL_RESULT_ROOT = Path("/data/yxl/eval_result/RoboDojo")

PI05_FINAL_STEP = 19999
OPENWAM_FINAL_STEP = 20000
OPENWAM_MIN_SAFETENSORS_BYTES = 15_000_000_000
EVAL_EPISODES_PER_TASK = 20
STALE_HEARTBEAT_SEC = 1800.0  # 30 minutes without heartbeat & log mtime -> reclaimable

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

ORDERED_TAGS = [
    "exp14_subtask",
    "exp01_none",
    "exp15_dual",
    "exp12_chunk",
    "exp13_kf",
    "exp11_half",
]


def log_line(log_file: Path, node: str, msg: str) -> None:
    log_file.parent.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    full = f"[{stamp}][{node}] {msg}"
    print(full, flush=True)
    with open(log_file, "a", encoding="utf-8") as fp:
        fp.write(full + "\n")


@contextmanager
def nfs_global_lock() -> Iterator[None]:
    """Acquire an NFSv4-safe exclusive file lock across cluster nodes."""
    CLAIMS_DIR.mkdir(parents=True, exist_ok=True)
    lock_file = CLAIMS_DIR / "_scheduler.flock"
    fd = os.open(str(lock_file), os.O_CREAT | os.O_RDWR, 0o664)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)


class NFSJobCoordinator:
    """Atomic cross-node job claim & heartbeat manager over shared NFS."""

    def __init__(self, node: str) -> None:
        self.node = node
        CLAIMS_DIR.mkdir(parents=True, exist_ok=True)

    def _claim_path(self, job_id: str) -> Path:
        return CLAIMS_DIR / f"{job_id}.json"

    def read_claim_unlocked(self, job_id: str) -> dict | None:
        cp = self._claim_path(job_id)
        if not cp.is_file():
            return None
        try:
            return json.loads(cp.read_text(encoding="utf-8"))
        except Exception:
            return None

    def is_claimed_elsewhere(self, job_id: str) -> bool:
        data = self.read_claim_unlocked(job_id)
        if data is None:
            return False
        if data.get("node") == self.node:
            return False
        now = time.time()
        hb = float(data.get("heartbeat_ts", 0.0))
        if (now - hb) <= STALE_HEARTBEAT_SEC:
            return True
        for ldir in (TRAIN_LOG_DIR, EVAL_LOG_DIR):
            lp = ldir / f"{job_id}.log"
            try:
                if lp.is_file() and (now - lp.stat().st_mtime) <= STALE_HEARTBEAT_SEC:
                    return True
            except OSError:
                pass
        return False

    def try_claim(self, job_id: str, gpus: list[int]) -> bool:
        now = time.time()
        with nfs_global_lock():
            cur = self.read_claim_unlocked(job_id)
            if cur is not None and cur.get("node") != self.node:
                hb = float(cur.get("heartbeat_ts", 0.0))
                if (now - hb) <= STALE_HEARTBEAT_SEC:
                    return False
            payload = {
                "job_id": job_id,
                "node": self.node,
                "pid": os.getpid(),
                "gpus": gpus,
                "started_at": datetime.now().isoformat(),
                "heartbeat_ts": now,
            }
            tmp = self._claim_path(job_id).with_suffix(f".tmp.{self.node}.{os.getpid()}")
            tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            os.replace(tmp, self._claim_path(job_id))
            return True

    def update_pid_and_heartbeats(self, active: dict[str, tuple[int, list[int]]]) -> None:
        now = time.time()
        with nfs_global_lock():
            for job_id, (pid, gpus) in active.items():
                cp = self._claim_path(job_id)
                cur = self.read_claim_unlocked(job_id) or {}
                payload = {
                    "job_id": job_id,
                    "node": self.node,
                    "pid": pid,
                    "gpus": gpus,
                    "started_at": cur.get("started_at", datetime.now().isoformat()),
                    "heartbeat_ts": now,
                }
                tmp = cp.with_suffix(f".tmp.{self.node}.{os.getpid()}")
                tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
                os.replace(tmp, cp)

    def release(self, job_id: str, force: bool = False) -> None:
        with nfs_global_lock():
            cp = self._claim_path(job_id)
            if not cp.is_file():
                return
            cur = self.read_claim_unlocked(job_id)
            if force or cur is None or cur.get("node") == self.node:
                try:
                    cp.unlink()
                except FileNotFoundError:
                    pass


def query_external_busy_gpus() -> set[int]:
    """Return GPU indices currently used by any non-yaoxinglin process on this host."""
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
        # Also detect active external multi-sweep eval controllers (<2 days old)
        # that pause briefly on CPU between GPU worker waves across all 8 GPUs.
        now_ts = time.time()
        for p in Path("/proc").iterdir():
            if not p.name.isdigit():
                continue
            try:
                st = p.stat()
                if st.st_uid == 0 or st.st_uid == my_uid:
                    continue
                if (now_ts - st.st_mtime) > 172800.0:
                    continue
                cmd_s = (p / "cmdline").read_bytes().decode("utf-8", errors="ignore").replace("\x00", " ")
                if "resume_eval_controller.py" in cmd_s or "evaluation_worker.py" in cmd_s:
                    busy.update(range(8))
                    break
            except Exception:
                continue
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


def prepare_node_caches(node: str) -> dict[str, str]:
    dirs = {
        "TORCH_EXTENSIONS_DIR": f"/data/yxl/cache/torch_ext_{node}",
        "JAX_COMPILATION_CACHE_DIR": f"/data/yxl/cache/jax_{node}",
        "TRITON_CACHE_DIR": f"/data/yxl/cache/triton_{node}",
        "TORCHINDUCTOR_CACHE_DIR": f"/data/yxl/cache/inductor_{node}",
    }
    for p in dirs.values():
        Path(p).mkdir(parents=True, exist_ok=True)
    return dirs


@dataclass
class TrainJob40k:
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
    _cached_done: bool = False
    _last_done_check_ts: float = 0.0

    @property
    def req_gpus(self) -> int:
        return 2 if self.arch == "pi05" else 4

    @property
    def ckpt_name(self) -> str:
        action = "joint" if self.arch == "pi05" else "ee"
        return f"RoboDojo-cotrain10_40k_{self.exp_tag}-arx_x5-{action}-0"

    def active_pid(self) -> int:
        if self.proc is not None:
            return self.proc.pid
        if self.adopted_pid is not None:
            return self.adopted_pid
        return os.getpid()

    def poll_status(self) -> int | None:
        if self.proc is not None:
            return self.proc.poll()
        if self.adopted_pid is not None:
            if Path(f"/proc/{self.adopted_pid}").exists():
                return None
            return 0 if self.is_done(force=True) else 1
        return 1

    def is_done(self, force: bool = False) -> bool:
        if self._cached_done:
            return True
        now = time.time()
        if not force and self._last_done_check_ts > 0.0 and (now - self._last_done_check_ts) < 90.0:
            return False
        self._last_done_check_ts = now
        if self.arch == "pi05":
            pdir = PI05_CKPT_BASE / self.ckpt_name / str(PI05_FINAL_STEP) / "params"
            if pdir.is_dir():
                self._cached_done = True
                return True
            return False
        root = OPENWAM_CKPT_BASE / self.ckpt_name
        if not root.exists():
            return False
        for p in root.iterdir():
            sf = p / f"checkpoint_step_{OPENWAM_FINAL_STEP}.safetensors"
            if p.is_dir() and (p / "config.yaml").is_file() and sf.is_file():
                try:
                    if sf.stat().st_size >= OPENWAM_MIN_SAFETENSORS_BYTES:
                        self._cached_done = True
                        return True
                except OSError:
                    continue
        return False


def resolve_openwam_20k_warmstart_dir(exp_tag: str) -> Path:
    root = OPENWAM_CKPT_BASE / f"RoboDojo-cotrain10_20k_{exp_tag}-arx_x5-ee-0"
    if not root.exists():
        raise FileNotFoundError(f"Missing 20k OpenWAM root dir: {root}")
    valid: list[Path] = []
    for p in sorted(root.iterdir()):
        sf = p / f"checkpoint_step_{OPENWAM_FINAL_STEP}.safetensors"
        if p.is_dir() and (p / "config.yaml").is_file() and sf.is_file():
            try:
                if sf.stat().st_size >= OPENWAM_MIN_SAFETENSORS_BYTES:
                    valid.append(p)
            except OSError:
                continue
    if not valid:
        raise FileNotFoundError(f"No valid 20k safetensors checkpoint under {root}")
    return valid[-1]


def launch_train_job(job: TrainJob40k, gpus: list[int], node: str, node_caches: dict[str, str]) -> None:
    TRAIN_LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_path = TRAIN_LOG_DIR / f"{job.job_id}.log"
    job.log_path = log_path
    job.gpus = gpus
    gpu_str = ",".join(str(g) for g in gpus)

    env = os.environ.copy()
    env["PATH"] = f"/data/yxl/miniconda3/bin:{env.get('PATH', '')}"
    env["HF_HOME"] = "/data/yxl/cache/huggingface"
    env["HF_ENDPOINT"] = "https://hf-mirror.com"
    env["WANDB_MODE"] = "disabled"
    env["CUDA_VISIBLE_DEVICES"] = gpu_str
    env.update(node_caches)

    if job.arch == "pi05":
        ckpt_dir = PI05_CKPT_BASE / job.ckpt_name
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        env["XLA_PYTHON_CLIENT_MEM_FRACTION"] = "0.78"
        env["HF_LEROBOT_HOME"] = "/data/yxl/datasets/lerobot_cache"
        env["HF_DATASETS_CACHE"] = "/data/yxl/cache/hf_datasets"
        env["OPENPI_DATA_HOME"] = "/data/yxl/cache/openpi"
        cmd = [
            "/data/yxl/conda_envs/pi05_venv/bin/python",
            "-u",
            "scripts/train.py",
            f"pi05_cotrain10_40k_{job.exp_tag}",
            f"--exp-name={job.ckpt_name}",
            "--fsdp-devices=2",
            "--batch-size=32",
            f"--checkpoint-dir-override={ckpt_dir}",
            "--seed=40",
            "--overwrite",
        ]
        cwd = "/data/yxl/repos/RoboDojo/XPolicyLab/policy/Pi_05/openpi"
    else:
        ckpt_dir = OPENWAM_CKPT_BASE / job.ckpt_name
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        port = job.master_port + (100 if "a800" in node else 0)
        env["STAGE1_GOAL_MODE"] = job.goal_mode
        env["MASTER_ADDR"] = "127.0.0.1"
        env["MASTER_PORT"] = str(port)
        env["OMP_NUM_THREADS"] = "12"
        env["TOKENIZERS_PARALLELISM"] = "false"
        cmd = [
            "/data/yxl/conda_envs/openwam/bin/torchrun",
            "--nnodes",
            "1",
            "--nproc_per_node",
            "4",
            "--node_rank",
            "0",
            "--master_addr",
            "127.0.0.1",
            "--master_port",
            str(port),
            "scripts/train.py",
            "dataloader=robodojo",
            "dataloader.dataset_dir=/data/yxl/datasets/RoboDojo/data/RoboDojo",
            f"training.output_path={ckpt_dir}",
            f"training.finetune_ckpt_path={resolve_openwam_20k_warmstart_dir(job.exp_tag)}",
            "training.num_epochs=null",
            f"training.max_steps={OPENWAM_FINAL_STEP}",
            "training.save_steps=5000",
            "training.keep_last_k_ckpts=1",
            "training.save_full_states_for_resume=true",
            "training.keep_final_resume_state=true",
            "training.keep_last_k_resume_states=1",
            "training.batch_size=8",
            "training.gradient_accumulation_steps=1",
            "training.offload_optimizer_device=none",
            "training.initialize_model_on_cpu=false",
            "training.learning_rate=3.5e-5",
            "training.lr_scheduler=cosine",
            "training.warmup_ratio=0.02",
            "training.lr_min_ratio=0.05",
            "training.dataset_num_workers=6",
            "project.seed=40",
            "project.wandb.project=null",
        ]
        cwd = "/data/yxl/repos/RoboDojo/XPolicyLab/policy/OpenWAM/OpenWAM"

    fp = open(log_path, "a", buffering=1)
    fp.write(f"\n=== Launching {job.job_id} on {node} GPUs {gpus} at {datetime.now().isoformat()} ===\n")
    fp.write("CMD: " + " ".join(cmd) + "\n\n")
    job.proc = subprocess.Popen(
        cmd,
        cwd=cwd,
        env=env,
        stdout=fp,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )


@dataclass
class EvalJob40k:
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
    _cached_ckpt_ready: bool = False
    _last_ckpt_check_ts: float = 0.0
    _cached_result_json: Path | None = None
    _last_result_check_ts: float = 0.0

    @property
    def ckpt_name(self) -> str:
        action = "joint" if self.arch == "pi05" else "ee"
        return f"RoboDojo-cotrain10_40k_{self.exp_tag}-arx_x5-{action}-0"

    @property
    def policy_name(self) -> str:
        return "Pi_05" if self.arch == "pi05" else "OpenWAM"

    def active_pid(self) -> int:
        if self.proc is not None:
            return self.proc.pid
        if self.adopted_pid is not None:
            return self.adopted_pid
        return os.getpid()

    def poll_status(self) -> int | None:
        if self.proc is not None:
            return self.proc.poll()
        if self.adopted_pid is not None:
            if Path(f"/proc/{self.adopted_pid}").exists():
                return None
            return 0 if self.find_result_json(force=True) is not None else 1
        return 1

    def resolve_openwam_ckpt_dir(self) -> Path | None:
        root = OPENWAM_CKPT_BASE / self.ckpt_name
        if not root.exists():
            return None
        valid: list[Path] = []
        for p in sorted(root.iterdir()):
            sf = p / f"checkpoint_step_{OPENWAM_FINAL_STEP}.safetensors"
            if p.is_dir() and (p / "config.yaml").is_file() and sf.is_file():
                try:
                    if sf.stat().st_size >= OPENWAM_MIN_SAFETENSORS_BYTES:
                        valid.append(p)
                except OSError:
                    continue
        return valid[-1] if valid else None

    def is_ckpt_ready(self, force: bool = False) -> bool:
        if self._cached_ckpt_ready:
            return True
        now = time.time()
        if not force and self._last_ckpt_check_ts > 0.0 and (now - self._last_ckpt_check_ts) < 90.0:
            return False
        self._last_ckpt_check_ts = now
        if self.arch == "pi05":
            pdir = PI05_CKPT_BASE / self.ckpt_name / str(PI05_FINAL_STEP) / "params"
            if pdir.is_dir():
                self._cached_ckpt_ready = True
                return True
            return False
        if self.resolve_openwam_ckpt_dir() is not None:
            self._cached_ckpt_ready = True
            return True
        return False

    def find_result_json(self, force: bool = False) -> Path | None:
        if self._cached_result_json is not None:
            return self._cached_result_json
        now = time.time()
        if not force and self._last_result_check_ts > 0.0 and (now - self._last_result_check_ts) < 90.0:
            return None
        self._last_result_check_ts = now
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
                        self._cached_result_json = c
                        return c
            except Exception:
                continue
        return None


def launch_eval_job(job: EvalJob40k, gpus: list[int], node: str, node_caches: dict[str, str]) -> None:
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
    env.update(node_caches)

    if job.arch == "pi05":
        env["OPENPI_TRAIN_CONFIG_NAME"] = f"pi05_cotrain10_40k_{job.exp_tag}"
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
        ckpt_dir = job.resolve_openwam_ckpt_dir()
        assert ckpt_dir is not None, f"Missing 40k checkpoint dir for {job.ckpt_name}"
        env["OPENWAM_CKPT_DIR"] = str(ckpt_dir)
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

    fp = open(log_path, "a", buffering=1)
    fp.write(f"\n=== Launching 40k Eval {job.job_id} on {node} GPUs {gpus} at {datetime.now().isoformat()} ===\n")
    fp.write("CMD: " + " ".join(cmd) + "\n\n")
    job.proc = subprocess.Popen(
        cmd,
        cwd=cwd,
        env=env,
        stdout=fp,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )


def detect_local_live_train(job: TrainJob40k) -> tuple[int, list[int]] | None:
    uid = os.getuid()
    for p in Path("/proc").iterdir():
        if not p.name.isdigit():
            continue
        try:
            if p.stat().st_uid != uid:
                continue
            cmd_s = (p / "cmdline").read_bytes().decode("utf-8", errors="ignore").replace("\x00", " ")
            matched = (
                (job.arch == "pi05" and f"pi05_cotrain10_40k_{job.exp_tag}" in cmd_s and "scripts/train.py" in cmd_s)
                or (job.arch == "openwam" and "torchrun" in cmd_s and job.ckpt_name in cmd_s)
            )
            if matched:
                env_s = (p / "environ").read_bytes().decode("utf-8", errors="ignore").split("\x00")
                gpus: list[int] = []
                for kv in env_s:
                    if kv.startswith("CUDA_VISIBLE_DEVICES="):
                        gpus = [int(x) for x in kv.split("=", 1)[1].split(",") if x.strip().isdigit()]
                return int(p.name), gpus
        except Exception:
            continue
    return None


def detect_local_live_eval(job: EvalJob40k) -> tuple[int, list[int]] | None:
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


def write_summary_atomic(all_train: list[TrainJob40k], all_eval: list[EvalJob40k], node: str) -> None:
    BASE_LOG_DIR.mkdir(parents=True, exist_ok=True)
    by_model: dict[str, dict] = {}
    for tj in all_train:
        key = f"{tj.arch}_{tj.exp_tag}"
        by_model[key] = {
            "arch": tj.arch,
            "exp_tag": tj.exp_tag,
            "goal_mode": tj.goal_mode,
            "ckpt_name": tj.ckpt_name,
            "train_40k_done": tj.is_done(),
            "tasks": {},
        }
    for ej in all_eval:
        key = f"{ej.arch}_{ej.exp_tag}"
        entry = by_model[key]
        rj = ej.find_result_json()
        if rj is not None:
            try:
                d = json.loads(rj.read_text(encoding="utf-8"))
                entry["tasks"][ej.task_name] = {
                    "success_rate": float(d.get("success_rate", 0.0)),
                    "score": float(d.get("score", 0.0)),
                    "num_episodes": max(int(d.get("eval_time", 0)), len(d.get("details", {}))),
                }
            except Exception:
                continue
    for entry in by_model.values():
        tvals = list(entry["tasks"].values())
        entry["completed_tasks"] = len(tvals)
        entry["mean_success_rate"] = round(sum(x["success_rate"] for x in tvals) / len(tvals), 4) if tvals else None
        entry["mean_score"] = round(sum(x["score"] for x in tvals) / len(tvals), 3) if tvals else None

    out = {
        "updated_at": datetime.now().isoformat(),
        "updated_by": node,
        "train_completed": sum(1 for v in by_model.values() if v["train_40k_done"]),
        "eval_completed": sum(v["completed_tasks"] for v in by_model.values()),
        "models": by_model,
    }
    with nfs_global_lock():
        tmp = SUMMARY_JSON.with_suffix(f".tmp.{node}.{os.getpid()}")
        tmp.write_text(json.dumps(out, indent=2), encoding="utf-8")
        os.replace(tmp, SUMMARY_JSON)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--node", type=str, default=socket.gethostname())
    parser.add_argument("--initial-grace-sec", type=float, default=15.0)
    parser.add_argument("--reclaim-grace-sec", type=float, default=300.0)
    parser.add_argument(
        "--drain",
        action="store_true",
        help="Drain mode: adopt already-running local jobs, do not launch new jobs, and exit cleanly once local jobs finish.",
    )
    args = parser.parse_args()

    node = args.node
    master_log = BASE_LOG_DIR / f"orchestrator_{node}.log"
    node_caches = prepare_node_caches(node)
    coord = NFSJobCoordinator(node)

    log_line(
        master_log,
        node,
        f"Phase 2 40k (Warm-Start 20k->40k) Dual-Node Worker started (initial_grace={args.initial_grace_sec}s, "
        f"reclaim_grace={args.reclaim_grace_sec}s, drain={args.drain})",
    )

    exp_map = dict(EXPS_6)
    all_train_jobs: list[TrainJob40k] = []
    # Interleave (OpenWAM [4 GPUs], Pi_05 [2 GPUs]) across priority tags so 8 GPUs pack 4+2+2 = 8 cleanly
    for idx, tag in enumerate(ORDERED_TAGS):
        gm = exp_map[tag]
        all_train_jobs.append(
            TrainJob40k(
                job_id=f"p2_40k_openwam_{tag}",
                arch="openwam",
                exp_tag=tag,
                goal_mode=gm,
                master_port=29820 + idx,
            )
        )
        all_train_jobs.append(
            TrainJob40k(
                job_id=f"p2_40k_pi05_{tag}",
                arch="pi05",
                exp_tag=tag,
                goal_mode=gm,
            )
        )

    all_eval_jobs: list[EvalJob40k] = []
    for tag in ORDERED_TAGS:
        gm = exp_map[tag]
        for arch in ("pi05", "openwam"):
            for tname in TASKS_10:
                all_eval_jobs.append(
                    EvalJob40k(
                        job_id=f"p2_40k_eval_{arch}_{tag}_{tname}",
                        arch=arch,
                        exp_tag=tag,
                        goal_mode=gm,
                        task_name=tname,
                    )
                )

    local_train_running: list[TrainJob40k] = []
    local_eval_running: list[EvalJob40k] = []

    # Adopt any already-running local jobs on restart
    for tj in all_train_jobs:
        if tj.is_done():
            coord.release(tj.job_id)
            continue
        live = detect_local_live_train(tj)
        if live is not None:
            pid, gpus = live
            tj.adopted_pid = pid
            tj.gpus = gpus
            tj.log_path = TRAIN_LOG_DIR / f"{tj.job_id}.log"
            local_train_running.append(tj)
            log_line(master_log, node, f"[ADOPT-TRAIN] {tj.job_id} PID={pid} GPUs={gpus}")
        else:
            coord.release(tj.job_id)

    for ej in all_eval_jobs:
        if ej.find_result_json() is not None:
            coord.release(ej.job_id)
            continue
        live = detect_local_live_eval(ej)
        if live is not None:
            pid, gpus = live
            ej.adopted_pid = pid
            ej.gpus = gpus
            ej.log_path = EVAL_LOG_DIR / f"{ej.job_id}.log"
            local_eval_running.append(ej)
            log_line(master_log, node, f"[ADOPT-EVAL] {ej.job_id} PID={pid} GPUs={gpus}")
        else:
            coord.release(ej.job_id)

    # Track per-GPU courtesy idle timers
    now0 = time.time()
    ext_init = query_external_busy_gpus()
    gpu_clean_since: dict[int, float | None] = {
        g: (None if g in ext_init else now0) for g in range(8)
    }
    gpu_saw_external: dict[int, bool] = {g: (g in ext_init) for g in range(8)}

    write_summary_atomic(all_train_jobs, all_eval_jobs, node)

    last_log_ts = 0.0
    last_pi05_launch_ts = 0.0
    spare_gpu_wait_since: float | None = None

    while True:
        now = time.time()

        # 1. Poll locally running training jobs
        still_tr: list[TrainJob40k] = []
        for tj in local_train_running:
            rc = tj.poll_status()
            if rc is None:
                still_tr.append(tj)
            elif rc == 0 and tj.is_done(force=True):
                coord.release(tj.job_id)
                log_line(master_log, node, f"[TRAIN-DONE] {tj.job_id} finished 20k->40k (+20,000 steps) cleanly!")
                write_summary_atomic(all_train_jobs, all_eval_jobs, node)
            else:
                coord.release(tj.job_id)
                tj.proc = None
                tj.adopted_pid = None
                tj.retries += 1
                log_line(
                    master_log,
                    node,
                    f"[TRAIN-EXIT] {tj.job_id} exited rc={rc} (retry_count={tj.retries}); check {tj.log_path}",
                )
        local_train_running = still_tr

        # 2. Poll locally running evaluation jobs
        still_ev: list[EvalJob40k] = []
        for ej in local_eval_running:
            rc = ej.poll_status()
            if rc is None:
                still_ev.append(ej)
            elif ej.find_result_json(force=True) is not None:
                coord.release(ej.job_id)
                rj = ej.find_result_json(force=True)
                sr_val = None
                if rj is not None:
                    try:
                        sr_val = json.loads(rj.read_text(encoding="utf-8")).get("success_rate")
                    except Exception:
                        pass
                log_line(master_log, node, f"[EVAL-DONE] {ej.job_id} (SR={sr_val})")
                write_summary_atomic(all_train_jobs, all_eval_jobs, node)
            else:
                coord.release(ej.job_id)
                ej.proc = None
                ej.adopted_pid = None
                ej.retries += 1
                log_line(
                    master_log,
                    node,
                    f"[EVAL-EXIT] {ej.job_id} exited rc={rc} (retry_count={ej.retries}); check {ej.log_path}",
                )
        local_eval_running = still_ev

        # 3. Refresh heartbeats for all active local jobs
        active_hb: dict[str, tuple[int, list[int]]] = {}
        for tj in local_train_running:
            active_hb[tj.job_id] = (tj.active_pid(), tj.gpus)
        for ej in local_eval_running:
            active_hb[ej.job_id] = (ej.active_pid(), ej.gpus)
        if active_hb:
            coord.update_pid_and_heartbeats(active_hb)

        # 4. Check global completion across both nodes
        global_train_done = sum(1 for tj in all_train_jobs if tj.is_done())
        global_eval_done = sum(1 for ej in all_eval_jobs if ej.find_result_json() is not None)
        if (
            global_train_done == len(all_train_jobs)
            and global_eval_done == len(all_eval_jobs)
            and not local_train_running
            and not local_eval_running
        ):
            write_summary_atomic(all_train_jobs, all_eval_jobs, node)
            log_line(master_log, node, "=== ALL 12 40K MODELS & 120 10-TASK EVALUATIONS 100% COMPLETE! ===")
            break

        if args.drain and not local_train_running and not local_eval_running:
            write_summary_atomic(all_train_jobs, all_eval_jobs, node)
            log_line(master_log, node, f"=== [DRAIN-COMPLETE] All local jobs on {node} finished; releasing node cleanly! ===")
            break

        # 5. Update external-user courtesy timers
        ext_busy = query_external_busy_gpus()
        free_mib = query_gpu_free_mib()
        for g in range(8):
            if g in ext_busy:
                gpu_clean_since[g] = None
                gpu_saw_external[g] = True
            elif gpu_clean_since[g] is None:
                gpu_clean_since[g] = now

        local_claimed = (
            {g for tj in local_train_running for g in tj.gpus}
            | {g for ej in local_eval_running for g in ej.gpus}
        )

        usable_gpus: list[int] = []
        for g in range(8):
            if g in local_claimed or g in ext_busy:
                continue
            cs = gpu_clean_since[g]
            if cs is None:
                continue
            req_grace = args.reclaim_grace_sec if gpu_saw_external[g] else args.initial_grace_sec
            if (now - cs) >= req_grace:
                usable_gpus.append(g)

        # 6. Priority 1: Schedule unclaimed 20k training jobs that fit on `avail_tr` (>=66 GiB free)
        local_train_ids = {tj.job_id for tj in local_train_running}
        unclaimed_trains = [
            tj
            for tj in all_train_jobs
            if tj.job_id not in local_train_ids
            and tj.retries < 3
            and not tj.is_done()
            and not coord.is_claimed_elsewhere(tj.job_id)
        ]

        avail_tr = [] if args.drain else [g for g in usable_gpus if free_mib.get(g, 0) >= 66000]
        scheduled_any = False
        for cand in unclaimed_trains:
            if len(avail_tr) < cand.req_gpus:
                continue
            if cand.arch == "pi05" and (time.time() - last_pi05_launch_ts) < 20.0:
                continue
            chosen = avail_tr[: cand.req_gpus]
            if not coord.try_claim(cand.job_id, chosen):
                continue
            launch_train_job(cand, chosen, node, node_caches)
            coord.update_pid_and_heartbeats({cand.job_id: (cand.active_pid(), chosen)})
            if cand.arch == "pi05":
                last_pi05_launch_ts = time.time()
            local_train_running.append(cand)
            spare_gpu_wait_since = None
            scheduled_any = True
            min_f = min(free_mib[g] for g in chosen)
            log_line(
                master_log,
                node,
                f"[LAUNCH-40K-TRAIN] {cand.job_id} ({cand.req_gpus} GPUs) -> GPUs {chosen} (min_free={min_f} MiB)",
            )
            time.sleep(8.0)
            break

        if scheduled_any:
            continue

        # 7. Priority 2: Zero-bubble closed-loop evaluation on spare GPUs
        # If a 4-GPU OpenWAM job is waiting and we have 1..3 free GPUs, give sibling jobs 180s to finish
        # and merge into 4 GPUs before backfilling a ~14-minute 1-GPU eval job.
        local_eval_ids = {ej.job_id for ej in local_eval_running}
        ready_evals = [
            ej
            for ej in all_eval_jobs
            if ej.job_id not in local_eval_ids
            and ej.retries < 3
            and ej.is_ckpt_ready()
            and ej.find_result_json() is None
            and not coord.is_claimed_elsewhere(ej.job_id)
        ]

        single_ev_gpus = [g for g in usable_gpus if free_mib.get(g, 0) >= 54000]
        split_ev_gpus = [g for g in usable_gpus if free_mib.get(g, 0) >= 34000]

        can_backfill_eval = False
        if args.drain:
            can_backfill_eval = False
        elif not unclaimed_trains:
            can_backfill_eval = True
            spare_gpu_wait_since = None
        elif single_ev_gpus:
            if spare_gpu_wait_since is None:
                spare_gpu_wait_since = now
            elif (now - spare_gpu_wait_since) >= 180.0:
                can_backfill_eval = True
        else:
            spare_gpu_wait_since = None

        if can_backfill_eval and ready_evals:
            chosen_ev: list[int] | None = None
            if single_ev_gpus:
                chosen_ev = [single_ev_gpus[0]]
            elif not unclaimed_trains and len(split_ev_gpus) >= 2:
                chosen_ev = split_ev_gpus[:2]

            if chosen_ev is not None:
                target_ev = ready_evals[0]
                if coord.try_claim(target_ev.job_id, chosen_ev):
                    launch_eval_job(target_ev, chosen_ev, node, node_caches)
                    coord.update_pid_and_heartbeats({target_ev.job_id: (target_ev.active_pid(), chosen_ev)})
                    local_eval_running.append(target_ev)
                    mode_str = "1-GPU co-located" if len(chosen_ev) == 1 else "2-GPU split"
                    log_line(
                        master_log,
                        node,
                        f"[LAUNCH-40K-EVAL] {target_ev.job_id} -> GPU(s) {chosen_ev} ({mode_str})",
                    )
                    time.sleep(10.0)
                    continue

        if (now - last_log_ts) >= 60.0:
            last_log_ts = now
            log_line(
                master_log,
                node,
                f"Status | Global Train: {global_train_done}/12 done (local_run={len(local_train_running)}, "
                f"unclaimed={len(unclaimed_trains)}) | Global Eval: {global_eval_done}/120 done "
                f"(local_run={len(local_eval_running)}, ready_unclaimed={len(ready_evals)}) | "
                f"usable_gpus={usable_gpus}, ext_busy={sorted(ext_busy)}",
            )

        time.sleep(10.0)


if __name__ == "__main__":
    main()
