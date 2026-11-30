"""The device lock that keeps two scripts from using the model at the same time."""
from __future__ import annotations

import fcntl
import os
from contextlib import contextmanager
from pathlib import Path

from . import config


@contextmanager
def device_lock():
    """Serialise model use so that parallel scripts queue instead of exhausting memory.

    One lock per value of CUDA_VISIBLE_DEVICES, so a machine with several GPUs runs one job on each.
    WSP_NO_LOCK=1 switches the lock off, for a GPU with room for several jobs.
    """
    if os.environ.get("WSP_NO_LOCK"):  # several jobs are meant to share the GPU
        yield
        return
    config.RUNS.mkdir(parents=True, exist_ok=True)
    gpu = os.environ.get("CUDA_VISIBLE_DEVICES", "").replace(",", "_")
    with open(config.RUNS / f".device{gpu}.lock", "w") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def claim(folder: Path, start: int) -> bool:
    """Whether this process should make the block of images that begins at `start` in `folder`.

    Always true unless WSP_SHARE is set. With it, copies of one command divide the blocks between
    them: the first copy to create the block's claim file makes the block and the others skip it.
    After a killed run, delete the .claim_* files before starting again.
    """
    if not os.environ.get("WSP_SHARE"):
        return True
    try:
        os.close(os.open(folder / f".claim_{start:05d}", os.O_CREAT | os.O_EXCL | os.O_WRONLY))
    except FileExistsError:
        return False
    return True
