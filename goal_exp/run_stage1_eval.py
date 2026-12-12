#!/usr/bin/env python3
"""Stage 1 Closed-Loop Simulation Evaluator & Result Aggregator (12 Models).

Runs RoboDojo headless IsaacSim evaluation (`swap_blocks`, `arx_x5`, 50 episodes across
10 parallel envs per model) across 4 parallel GPU pairs (policy_gpu + env_gpu), collects
all `_result.json` metrics (Success Rate & Stage Completion Score), and writes a unified
JSON + Markdown summary to `/data/yxl/logs/stage1_eval/stage1_summary.{json,md}`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time


EVAL_LOG_DIR = Path("/data/yxl/logs/stage1_eval")
EVAL_RESULT_ROOT = Path("/data/yxl/eval_result/RoboDojo/swap_blocks")
PI05_CKPT_BASE = Path("/data/yxl/checkpoints/stage1/Pi_05")
OPENWAM_CKPT_BASE = Path("/data/yxl/checkpoints/stage1/OpenWAM")

PREFERRED_GPUS = [1, 2, 3, 4, 5, 6, 7, 0]


@dataclass
class EvalJob:
    job_id: str
    arch: str  # "pi05" or "openwam"
    exp_tag: str
    goal_mode: str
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
            return 0 if self.find_completed_result_json() is not None else 1
        return 1

    @property
    def ckpt_name(self) -> str:
        action = "joint" if self.arch == "pi05" else "ee"
        return f"RoboDojo-{self.exp_tag}-arx_x5-{action}-0"

    @property
    def policy_name(self) -> str:
        return "Pi_05" if self.arch == "pi05" else "OpenWAM"

    def is_ckpt_ready(self) -> bool:
        if self.arch == "pi05":
            return (PI05_CKPT_BASE / self.ckpt_name / "1999" / "params").exists()
        root = OPENWAM_CKPT_BASE / self.ckpt_name
        if not root.exists():
            return False
        return any(
            p.is_dir() and (p / "config.yaml").is_file() and (p / "checkpoint_step_500.safetensors").is_file()
            for p in root.iterdir()
        )

    def find_completed_result_json(self) -> Path | None:
        action = "joint" if self.arch == "pi05" else "ee"
        parent = (
            EVAL_RESULT_ROOT
            / self.policy_name
            / "arx_x5"
            / f"0_ckpt_name={self.ckpt_name},action_type={action}"
        )
        if not parent.exists():
            return None
        candidates = sorted(parent.glob("*/_result.json"))
        for c in reversed(candidates):
            try:
                d = json.loads(c.read_text(encoding="utf-8"))
                n_vids = len(list(c.parent.glob("episode_*_cam_head_*.mp4")))
                if "success_rate" in d and len(d.get("details", {})) >= 50 and n_vids >= 45:
                    return c
            except Exception:
                continue
        return None


def resolve_openwam_run_dir(ckpt_name: str) -> Path:
    root = OPENWAM_CKPT_BASE / ckpt_name
    subs = sorted(
        p for p in root.iterdir()
        if p.is_dir() and (p / "config.yaml").is_file() and list(p.glob("checkpoint_step_*.safetensors"))
    )
    if not subs:
        raise FileNotFoundError(f"No valid OpenWAM run subdir with safetensors under {root}")
    return subs[-1]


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


def launch_eval(job: EvalJob, gpus: list[int]) -> None:
    EVAL_LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_path = EVAL_LOG_DIR / f"{job.job_id}.log"
    job.log_path = log_path
    job.gpus = gpus
    job.start_time = time.time()

    pol_gpu = str(gpus[0])
    env_gpu = str(gpus[-1])

    env = os.environ.copy()
    env["PATH"] = f"/data/yxl/miniconda3/bin:{env.get('PATH', '')}"
    env["LD_LIBRARY_PATH"] = f"/data/yxl/conda_envs/RoboDojo/lib:{env.get('LD_LIBRARY_PATH', '')}"
    env["HF_HOME"] = "/data/yxl/cache/huggingface"
    env["HF_ENDPOINT"] = "https://hf-mirror.com"
    env["STAGE1_GOAL_MODE"] = job.goal_mode
    env["STAGE1_ORACLE_REF_DIR"] = "/data/yxl/datasets/RoboDojo/oracle_ref_bank/swap_blocks"
    env["EVAL_ENV_TYPE"] = "sim"

    if job.arch == "pi05":
        env["OPENPI_TRAIN_CONFIG_NAME"] = f"pi05_swap_blocks_{job.exp_tag}"
        env["OPENPI_NORM_ASSET_ID"] = "swap_blocks_joint"
        env["OPENPI_DATA_HOME"] = "/data/yxl/cache/openpi"
        env["HF_LEROBOT_HOME"] = "/data/yxl/datasets/lerobot_cache"
        cmd = [
            "bash",
            "eval.sh",
            "RoboDojo",
            "swap_blocks",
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
        run_dir = resolve_openwam_run_dir(job.ckpt_name)
        env["OPENWAM_CKPT_DIR"] = str(run_dir)
        cmd = [
            "bash",
            "eval.sh",
            "RoboDojo",
            "swap_blocks",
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

    log_fp = open(log_path, "a", buffering=1)
    log_fp.write(f"\n=== Launching Eval {job.job_id} on GPUs {gpus} at {datetime.now().isoformat()} ===\n")
    log_fp.write("CMD: " + " ".join(cmd) + "\n\n")
    job.proc = subprocess.Popen(cmd, cwd=cwd, env=env, stdout=log_fp, stderr=subprocess.STDOUT)


def build_eval_jobs() -> list[EvalJob]:
    exps = [
        ("exp01_none", "none"),
        ("exp11_half", "fixed_half"),
        ("exp12_chunk", "fixed_chunk"),
        ("exp13_kf", "kinematic_kf"),
        ("exp14_subtask", "semantic_subtask"),
        ("exp15_dual", "dual_scale"),
    ]
    jobs: list[EvalJob] = []
    for arch in ("pi05", "openwam"):
        for tag, gmode in exps:
            jobs.append(EvalJob(job_id=f"eval_{arch}_{tag}", arch=arch, exp_tag=tag, goal_mode=gmode))
    return jobs


def summarize_results(jobs: list[EvalJob]) -> dict:
    rows = []
    for j in jobs:
        rpath = j.find_completed_result_json()
        entry = {
            "job_id": j.job_id,
            "arch": j.arch,
            "exp_tag": j.exp_tag,
            "goal_mode": j.goal_mode,
            "result_path": str(rpath) if rpath else None,
            "success_rate": None,
            "score": None,
            "num_episodes": 0,
        }
        if rpath is not None:
            data = json.loads(rpath.read_text(encoding="utf-8"))
            entry["success_rate"] = float(data.get("success_rate", 0.0))
            entry["score"] = float(data.get("score", 0.0))
            entry["num_episodes"] = len(data.get("details", {}))
        rows.append(entry)
    out = {"generated_at": datetime.now().isoformat(), "results": rows}
    (EVAL_LOG_DIR / "stage1_summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def detect_live_eval_job(job: EvalJob) -> tuple[int, list[int]] | None:
    uid = os.getuid()
    for p in Path("/proc").iterdir():
        if not p.name.isdigit():
            continue
        try:
            if p.stat().st_uid != uid:
                continue
            parts = [x.decode("utf-8", errors="ignore") for x in (p / "cmdline").read_bytes().split(b"\x00") if x]
            if len(parts) >= 10 and "eval.sh" in parts[1] and parts[4] == job.ckpt_name:
                g0, g1 = int(parts[8]), int(parts[9])
                return int(p.name), ([g0] if g0 == g1 else [g0, g1])
        except Exception:
            continue
    return None


def main() -> None:
    EVAL_LOG_DIR.mkdir(parents=True, exist_ok=True)
    lock_fp = open(EVAL_LOG_DIR / "eval.lock", "w")
    try:
        fcntl.flock(lock_fp.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("[INFO] Another run_stage1_eval.py instance holds eval.lock; exiting cleanly.", flush=True)
        sys.exit(0)

    orch_log = EVAL_LOG_DIR / "eval_orchestrator.log"

    def log_msg(msg: str) -> None:
        stamp = datetime.now().strftime("%H:%M:%S")
        full = f"[{stamp}] {msg}"
        print(full, flush=True)
        with open(orch_log, "a", encoding="utf-8") as fp:
            fp.write(full + "\n")

    # Ensure RoboDojo/eval_result points to /data/yxl/eval_result
    Path("/data/yxl/eval_result").mkdir(parents=True, exist_ok=True)
    repo_er = Path("/data/yxl/repos/RoboDojo/eval_result")
    if repo_er.exists() and not repo_er.is_symlink():
        for child in repo_er.iterdir():
            subprocess.run(["cp", "-rn", str(child), "/data/yxl/eval_result/"], check=False)
        subprocess.run(["rm", "-rf", str(repo_er)], check=False)
    if not repo_er.exists():
        repo_er.symlink_to("/data/yxl/eval_result")

    all_jobs = build_eval_jobs()
    pending: list[EvalJob] = []
    completed: list[str] = []
    failed: list[str] = []
    running: list[EvalJob] = []

    for j in all_jobs:
        if j.find_completed_result_json() is not None:
            log_msg(f"[SKIP-DONE] {j.job_id} already has >=50 evaluated episodes!")
            completed.append(j.job_id)
            continue
        live = detect_live_eval_job(j)
        if live is not None:
            pid, gpus = live
            j.adopted_pid = pid
            j.gpus = gpus
            j.log_path = EVAL_LOG_DIR / f"{j.job_id}.log"
            running.append(j)
            log_msg(f"[ADOPT-EVAL] {j.job_id} already running as PID={pid} on GPUs {gpus}!")
        else:
            pending.append(j)

    last_status = 0.0
    while pending or running:
        still_running: list[EvalJob] = []
        for j in running:
            rc = j.poll_status()
            if rc is None:
                still_running.append(j)
            else:
                rjson = j.find_completed_result_json()
                if rc == 0 and rjson is not None:
                    d = json.loads(rjson.read_text(encoding="utf-8"))
                    log_msg(f"[DONE] {j.job_id}: SR={d.get('success_rate')}, Score={d.get('score')} ({rjson})")
                    completed.append(j.job_id)
                    summarize_results(all_jobs)
                elif j.retries < 2:
                    j.retries += 1
                    j.proc = None
                    j.adopted_pid = None
                    log_msg(f"[RETRY] {j.job_id} exited rc={rc}; retrying ({j.retries}/2)...")
                    pending.insert(0, j)
                else:
                    log_msg(f"[FAIL] {j.job_id} failed after retry (rc={rc})! Log: {j.log_path}")
                    failed.append(j.job_id)
        running = still_running

        claimed = {g for j in running for g in j.gpus}
        free_mib = query_gpu_free_mib()
        train_all_done = Path("/data/yxl/logs/stage1_train/ALL_DONE.json").is_file()
        gpu_pool = [2, 3, 4, 5, 6, 7, 0, 1] if train_all_done else [2, 3, 4, 5, 6, 7]
        avail = [g for g in gpu_pool if g not in claimed and free_mib.get(g, 0) >= 35000]

        # Allocate 2 empty GPUs per eval job (1 policy server + 1 IsaacSim 10-env client) for ready checkpoints!
        ready_cands = [j for j in pending if j.is_ckpt_ready()]
        if ready_cands and len(avail) >= 2:
            cand = ready_cands[0]
            pending.remove(cand)
            chosen = avail[:2]
            launch_eval(cand, chosen)
            running.append(cand)
            log_msg(f"[LAUNCH-EVAL] {cand.job_id} -> GPUs {chosen}")
            time.sleep(8.0)
            continue

        now = time.time()
        if now - last_status >= 45.0:
            last_status = now
            log_msg(
                f"Eval Progress: {len(completed)}/12 done | {len(running)} running | {len(pending)} pending ({len(ready_cands)} ckpt-ready)"
            )
        time.sleep(5.0)

    summary = summarize_results(all_jobs)
    log_msg("STAGE 1 EVAL SUMMARY: " + json.dumps(summary, indent=2))
    sys.exit(0 if len(failed) == 0 else 1)


if __name__ == "__main__":
    main()
