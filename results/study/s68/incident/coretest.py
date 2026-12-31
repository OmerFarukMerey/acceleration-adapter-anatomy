# Pin to one CPU core and repeat deterministic numpy work; every repeat and every core must give the same digest.
import hashlib, os, sys, time, zlib
import numpy as np
core, secs = int(sys.argv[1]), float(sys.argv[2])
os.sched_setaffinity(0, {core})
rng = np.random.default_rng(12345)
x32 = rng.standard_normal((72, 1024), dtype=np.float32)
a32 = rng.standard_normal((192, 192), dtype=np.float32)
blob = rng.integers(0, 255, 1 << 20, dtype=np.uint8).tobytes()
def once():
    x = x32.astype(np.float64)
    u = x / np.linalg.norm(x, axis=-1, keepdims=True)
    g = u @ u.T
    d = np.einsum("ij,ij->i", u, u)
    m = (a32 @ a32.T).astype(np.float32)
    e = np.exp(x32[:8] * 0.1)
    z = zlib.crc32(zlib.compress(blob[:262144], 1))
    h = hashlib.sha256()
    for part in (g.tobytes(), d.tobytes(), m.tobytes(), e.tobytes(), str(z).encode(), blob):
        h.update(part)
    return h.hexdigest(), float(np.abs(d - 1).max())
ref, n, bad, worst = None, 0, 0, 0.0
t0 = time.time()
while time.time() - t0 < secs:
    h, dev = once()
    worst = max(worst, dev)
    if ref is None:
        ref = h
    elif h != ref:
        bad += 1
    n += 1
print("core", core, "reps", n, "changed", bad, "max|u.u-1| %.2e" % worst, "digest", ref[:16], flush=True)
