"""The device lock that keeps two scripts from using the model at the same time."""
from __future__ import annotations

import fcntl
import os
from contextlib import contextmanager

from . import config


@contextmanager
def device_lock():
    """Serialise model use so that parallel scripts queue instead of exhausting memory.

    One lock per value of CUDA_VISIBLE_DEVICES, so a machine with several GPUs runs one job on each.
    """
    config.RUNS.mkdir(parents=True, exist_ok=True)
    gpu = os.environ.get("CUDA_VISIBLE_DEVICES", "").replace(",", "_")
    with open(config.RUNS / f".device{gpu}.lock", "w") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)
