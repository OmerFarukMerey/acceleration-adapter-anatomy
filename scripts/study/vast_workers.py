"""Local POSIX worker supervisor for a single already allocated multi-GPU machine."""

from __future__ import annotations

from collections import deque
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
import fcntl
import math
import os
import signal
import subprocess
import sys
import time

from s63_plan import canon, publish, read


@contextmanager
def exclusive(folder):
    """Keep the lock alive in child processes even if the supervisor is killed."""
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "supervisor.lock").open("a") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"coordinator or workers are still active in {folder}") from exc
        yield f.fileno()


class Meter:
    """Estimate whole-node spend, including idle GPUs while this command runs.

    Periodic checkpoints survive restart. The study ledgers separately reserve
    projected work for individual blocks. Neither ledger controls provider billing.
    """

    def __init__(self, folder, hourly, limit, *, synthetic=False):
        if not all(math.isfinite(x) and x > 0 for x in (hourly, limit)):
            raise ValueError("need positive finite hourly rate and allowance")
        self.path = folder / "wall.json"
        self.state = read(self.path) if self.path.exists() else {"usd": 0.0, "seconds": 0.0, "stages": {}}
        self.rate = 0.0 if synthetic else hourly / 3600
        self.limit = limit
        self.mark = self.saved = time.monotonic()
        self.phase = "preflight"
        self.pilot = False

    def snapshot(self, *, force=False):
        now = time.monotonic()
        elapsed = now - self.mark
        self.mark = now
        self.state["usd"] += elapsed * self.rate
        self.state["seconds"] += elapsed
        stages = self.state["stages"]
        stages[self.phase] = stages.get(self.phase, 0) + elapsed * self.rate
        if force or now - self.saved >= 2:
            self.state.update(last_checkpoint=time.time(), last_hourly=self.rate * 3600)
            publish(self.path, self.state, replace=True)
            self.saved = now

    def check(self):
        self.snapshot()
        if self.state["usd"] >= self.limit or (self.pilot and self.state["stages"][self.phase] >= 5):
            raise RuntimeError(
                "coordinator time allowance exhausted. Checkpoints retained. Check provider billing."
            )

    def enter(self, name, *, pilot=False):
        self.snapshot(force=True)
        self.phase, self.pilot = name, pilot
        self.check()

    def remaining(self):
        self.check()
        left = self.limit - self.state["usd"]
        return min(left, 5 - self.state["stages"][self.phase]) if self.pilot else left


@dataclass(frozen=True)
class Job:
    name: str
    command: tuple[str, ...]
    # None means one coordinator that sees all GPUs (e.g. GenEval).
    shard: int | None = None


def _stop(processes):
    # Linux workers have a dedicated group, including any GenEval grandchildren.
    # Local CPU fixtures on macOS do not have permission to signal process groups.
    def send(p, sig):
        if sys.platform == "linux":
            try:
                os.killpg(p.pid, sig)
            except ProcessLookupError:
                return
        else:
            p.send_signal(sig)

    for p in processes:
        send(p, signal.SIGTERM)
    deadline = time.monotonic() + 5
    for p in processes:
        try:
            p.wait(timeout=max(0.0, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            pass
    for p in processes:
        send(p, signal.SIGKILL)
        p.wait()


class Workers:
    """Barrier between stages, one job per visible device, bounded independent retries."""

    def __init__(self, folder, devices, *, lock_fd, meter, retries=1, timeout=None):
        if len(devices) not in (1, 2, 4) or len(set(devices)) != len(devices):
            raise ValueError("distinct GPU identifiers required")
        self.folder, self.devices = folder, devices
        self.lock_fd, self.meter = lock_fd, meter
        self.retries, self.timeout = retries, timeout
        self.logs = folder / "logs"
        self.logs.mkdir(parents=True, exist_ok=True)

    def event(self, **data):
        with (self.folder / "events.jsonl").open("ab") as out:
            out.write(canon(dict(time=time.time(), **data)) + b"\n")
            out.flush()
            os.fsync(out.fileno())

    def launch(self, job, attempt, visible):
        env = dict(
            os.environ,
            CUDA_VISIBLE_DEVICES=visible,
            WSP_DEVICE="cuda",
            PYTHONDONTWRITEBYTECODE="1",
            HF_HUB_OFFLINE="1",
            TRANSFORMERS_OFFLINE="1",
            MPLBACKEND="Agg",
            TOKENIZERS_PARALLELISM="false",
        )
        for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
            env.setdefault(key, "1")
        file = self.logs / f"{time.time_ns()}-{job.name}-{attempt}.log"
        with ExitStack() as stack:
            out = stack.enter_context(file.open("xb"))
            stdout = (
                stack.enter_context(file.with_suffix(".json").open("xb"))
                if job.name.endswith("-audit")
                else out
            )
            p = subprocess.Popen(
                job.command,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=stdout,
                stderr=out,
                start_new_session=True,
                pass_fds=(self.lock_fd,),
            )
        return p, file

    def run(self, jobs, *, retry=True):
        """Return final logs, never treating a nonzero exit as stage completion."""
        if not jobs or len({j.name for j in jobs}) != len(jobs):
            raise ValueError("missing or duplicate job")
        if any(j.shard is None for j in jobs) and len(jobs) > 1:
            raise ValueError("coordinator jobs must run alone")
        if len({j.shard for j in jobs}) != len(jobs) or any(
            j.shard is not None and not 0 <= j.shard < len(self.devices) for j in jobs
        ):
            raise ValueError("invalid or duplicate shard")
        waiting = deque((j, 0, None) for j in jobs)
        active = {}
        results = {}
        free = deque(self.devices)
        print(
            f"Starting {jobs[0].name} ({len(jobs)} process{'es' if len(jobs) > 1 else ''})",
            file=sys.stderr,
            flush=True,
        )
        try:
            while waiting or active:
                self.meter.check()
                while free and waiting:
                    job, attempt, failed_device = waiting.popleft()
                    # Prefer the designated card. If a shard failed, a healthy
                    # idle card may finish its unchanged deterministic work.
                    preferred = self.devices[job.shard or 0]
                    if attempt and job.shard is not None and len(self.devices) > 1:
                        device = next((d for d in free if d != failed_device), None)
                        if device is None and active:
                            # Do not burn through the retry limit on a sick card.
                            waiting.appendleft((job, attempt, failed_device))
                            break
                        device = device or free[0]
                        free.remove(device)
                    elif not attempt and preferred in free:
                        device = preferred
                        free.remove(device)
                    else:
                        device = free.popleft()
                    visible = device if job.shard is not None else ",".join(self.devices)
                    p, file = self.launch(job, attempt, visible)
                    active[p] = (job, attempt, device, file, time.monotonic())
                    self.event(
                        job=job.name,
                        event="start",
                        device=visible,
                        shard=job.shard,
                        attempt=attempt,
                        pid=p.pid,
                        log=str(file),
                    )
                for p, (job, attempt, device, file, start) in list(active.items()):
                    rc = p.poll()
                    if rc is None:
                        if not self.timeout or time.monotonic() - start < self.timeout:
                            continue
                        _stop([p])
                        rc = -signal.SIGKILL
                    del active[p]
                    free.append(device)
                    self.event(
                        job=job.name,
                        event="exit",
                        attempt=attempt,
                        returncode=rc,
                        seconds=time.monotonic() - start,
                        log=str(file),
                    )
                    if rc == 0:
                        results[job.name] = file.with_suffix(".json") if job.name.endswith("-audit") else file
                        continue
                    # A dead detector coordinator may have left an external child.
                    if job.shard is None:
                        _stop([p])
                    with file.open("rb") as f:
                        f.seek(max(0, file.stat().st_size - 2000))
                        tail = f.read().decode(errors="replace")
                    permanent = any(
                        t in tail
                        for t in (
                            "exceeds $",
                            "ValueError:",
                            "PermissionError:",
                            "FileNotFoundError:",
                            "sanity failed",
                            "No space left",
                            "CUDA out of memory",
                            "usage:",
                        )
                    )
                    if not retry or permanent or attempt >= self.retries:
                        raise RuntimeError(f"{job.name} exited {rc}. See {file}\n{tail}")
                    print(f"Retrying {job.name} from receipts after exit {rc}", file=sys.stderr, flush=True)
                    waiting.append((job, attempt + 1, device))
                if active:
                    time.sleep(0.1)
            self.meter.check()
            return results
        finally:
            _stop(list(active))
            self.meter.snapshot(force=True)
