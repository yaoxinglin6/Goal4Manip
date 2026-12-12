"""Serialize simulator and Rubric transactions for the same result file."""

from contextlib import contextmanager
import fcntl
import os
from pathlib import Path

PENDING_VIDEO_DIR = "._publishing_videos"


@contextmanager
def result_lock(path: Path):
    path = path.resolve()
    lock = path.with_name(f".{path.name}.lock")
    try:
        fd = os.open(lock, os.O_CREAT | os.O_RDWR, 0o666)
    except PermissionError:
        fd = os.open(lock, os.O_CREAT | os.O_RDONLY, 0o666)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        os.close(fd)
