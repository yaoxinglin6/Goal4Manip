#!/usr/bin/env python3
"""Courtesy GPU Standby Watcher for Phase 2 Evaluation.

Keeps 0 GPU processes running while other users occupy the cluster (`< 6` completely empty GPUs).
Polls `nvidia-smi` every 60s on CPU only (`0 MiB` VRAM, `0%` GPU).
Once >= 6 GPUs have 0 external processes and < 1500 MiB used continuously for 10 consecutive minutes
(600s debounce so multi-stage jobs of other users are never interrupted between runs),
automatically execs `/data/yxl/repos/goal_exp/run_phase2_pipeline.py` to resume from existing `_result.json`s.
"""

from __future__ import annotations

from datetime import datetime
import os
from pathlib import Path
import pwd
import subprocess
import sys
import time

LOG_PATH = Path("/data/yxl/logs/phase2_orchestrator.log")
PIPELINE_SCRIPT = "/data/yxl/repos/goal_exp/run_phase2_pipeline.py"
PYTHON_BIN = "/data/yxl/miniconda3/bin/python"

MIN_IDLE_GPUS_TO_RESUME = 6
DEBOUNCE_CHECKS = 10
CHECK_INTERVAL_SEC = 60.0


def log_line(msg: str) -> None:
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    full = f"[{stamp}] {msg}"
    print(full, flush=True)
    with open(LOG_PATH, "a", encoding="utf-8") as fp:
        fp.write(full + "\n")


def inspect_gpu_occupancy() -> tuple[list[int], dict[int, list[str]]]:
    """Return (completely_idle_gpus, {busy_gpu_idx: [external_usernames]})."""
    my_uid = os.getuid()

    # 1. Query memory.used per GPU
    mem_out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,uuid,memory.used", "--format=csv,noheader,nounits"],
        text=True,
    )
    uuid_to_idx: dict[str, int] = {}
    used_mib: dict[int, int] = {}
    for ln in mem_out.strip().splitlines():
        parts = [x.strip() for x in ln.split(",")]
        if len(parts) == 3:
            idx = int(parts[0])
            uuid_to_idx[parts[1]] = idx
            used_mib[idx] = int(parts[2])

    ext_users_by_gpu: dict[int, set[str]] = {}

    # 2. Check compute apps
    comp_out = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader"],
        text=True,
    )
    for ln in comp_out.strip().splitlines():
        parts = [x.strip() for x in ln.split(",")]
        if len(parts) == 2 and parts[1].isdigit():
            gidx = uuid_to_idx.get(parts[0])
            pid = int(parts[1])
            pdir = Path(f"/proc/{pid}")
            if gidx is not None and pdir.exists():
                st_uid = pdir.stat().st_uid
                if st_uid != my_uid:
                    uname = pwd.getpwuid(st_uid).pw_name
                    ext_users_by_gpu.setdefault(gidx, set()).add(uname)

    # 3. Also check pmon -c 1 for any graphics (G) or compute (C) PIDs
    try:
        pmon_out = subprocess.check_output(["nvidia-smi", "pmon", "-c", "1"], text=True)
        for ln in pmon_out.splitlines():
            ln = ln.strip()
            if not ln or ln.startswith("#"):
                continue
            cols = ln.split()
            if len(cols) >= 2 and cols[0].isdigit() and cols[1].isdigit():
                gidx = int(cols[0])
                pid = int(cols[1])
                pdir = Path(f"/proc/{pid}")
                if pdir.exists():
                    st_uid = pdir.stat().st_uid
                    if st_uid != my_uid:
                        uname = pwd.getpwuid(st_uid).pw_name
                        ext_users_by_gpu.setdefault(gidx, set()).add(uname)
    except Exception:
        pass

    idle_gpus = [
        g for g in sorted(used_mib)
        if g not in ext_users_by_gpu and used_mib[g] < 1500
    ]
    busy_map = {g: sorted(us) for g, us in sorted(ext_users_by_gpu.items())}
    return idle_gpus, busy_map


def main() -> None:
    log_line(
        f"[COURTESY-STANDBY] All our GPU processes stopped. Waiting for >={MIN_IDLE_GPUS_TO_RESUME} "
        f"completely idle GPUs continuously for {DEBOUNCE_CHECKS} minutes before auto-resuming Phase 2..."
    )
    consec_ok = 0
    step_idx = 0
    while True:
        idle_gpus, busy_map = inspect_gpu_occupancy()
        if len(idle_gpus) >= MIN_IDLE_GPUS_TO_RESUME:
            consec_ok += 1
            log_line(
                f"[COURTESY-STANDBY] Idle check {consec_ok}/{DEBOUNCE_CHECKS} passed: "
                f"idle_gpus={idle_gpus}, external_busy={busy_map}"
            )
            if consec_ok >= DEBOUNCE_CHECKS:
                log_line(
                    f"[COURTESY-RESUME] Other users finished (idle_gpus={idle_gpus} for {DEBOUNCE_CHECKS} min)! "
                    f"Auto-resuming {PIPELINE_SCRIPT}..."
                )
                os.execv(PYTHON_BIN, [PYTHON_BIN, "-u", PIPELINE_SCRIPT])
        else:
            if consec_ok > 0 or step_idx % 5 == 0:
                log_line(
                    f"[COURTESY-STANDBY] Yielding GPUs to other users: "
                    f"idle_gpus={idle_gpus}, external_busy={busy_map}"
                )
            consec_ok = 0
        step_idx += 1
        time.sleep(CHECK_INTERVAL_SEC)


if __name__ == "__main__":
    main()
