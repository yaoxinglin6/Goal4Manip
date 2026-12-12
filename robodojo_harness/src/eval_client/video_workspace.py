"""Give each active encoder private scratch files and reclaim them after a process crash."""

from contextlib import contextmanager
import fcntl
import os
from pathlib import Path
import shutil
import tempfile

from utils.result_lock import result_lock


@contextmanager
def encoder_workspace(run_dir: Path):
    root = run_dir / "_stream"
    root.mkdir(parents=True, exist_ok=True)
    # Lock a regular .writer.lock file with O_RDWR so PolarFS/NFSv4 flock(LOCK_EX) never raises EBADF.
    with result_lock(run_dir / "_result.json"):
        for previous in root.glob("writer-*"):
            if not previous.is_dir():
                continue
            lock_file = previous / ".writer.lock"
            try:
                handle = os.open(lock_file, os.O_CREAT | os.O_RDWR, 0o666)
            except (FileNotFoundError, PermissionError, OSError):
                continue
            try:
                try:
                    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except (BlockingIOError, OSError):
                    continue
                try:
                    shutil.rmtree(previous)
                except (FileNotFoundError, PermissionError, OSError):
                    pass
            finally:
                os.close(handle)
        workspace = Path(tempfile.mkdtemp(prefix="writer-", dir=root))
        handle = os.open(workspace / ".writer.lock", os.O_CREAT | os.O_RDWR, 0o666)
        fcntl.flock(handle, fcntl.LOCK_EX)
    try:
        yield workspace
    finally:
        try:
            shutil.rmtree(workspace)
        finally:
            os.close(handle)
