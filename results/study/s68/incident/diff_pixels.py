# Read-only: for every image that differs between the two executions, measure how large the pixel difference is.
import hashlib, os, collections
import numpy as np
from PIL import Image
new = "/workspace/aaa/runs/direction-study/s68-v1/real/confirmation/turbo4/images"
old = "/workspace/s68-first-run/confirmation/turbo4/images"
rows = []
for case in sorted(os.listdir(new)):
    for f in sorted(os.listdir(f"{new}/{case}")):
        if not f.endswith(".png"):
            continue
        a = open(f"{new}/{case}/{f}", "rb").read()
        b = open(f"{old}/{case}/{f}", "rb").read()
        if a == b:
            continue
        x = np.asarray(Image.open(f"{new}/{case}/{f}").convert("RGB")).astype(np.int16)
        y = np.asarray(Image.open(f"{old}/{case}/{f}").convert("RGB")).astype(np.int16)
        d = np.abs(x - y)
        rows.append((case, f[:-4], int(d.max()), float(d.mean()), float((d > 0).mean()), float((d > 8).mean())))
print("different images", len(rows))
print("arms", dict(collections.Counter(r[1] for r in rows)))
print("cases with a difference", len({r[0] for r in rows}))
pairs = sorted({int(r[0].split("-p")[1][:4]) for r in rows})
print("pair index range", pairs[0], pairs[-1], "| distinct pairs", len(pairs))
mx = np.array([r[2] for r in rows]); mean = np.array([r[3] for r in rows]); frac = np.array([r[4] for r in rows]); big = np.array([r[5] for r in rows])
print("max abs pixel diff (0-255): min %d median %d max %d" % (mx.min(), np.median(mx), mx.max()))
print("mean abs pixel diff: min %.4f median %.4f max %.4f" % (mean.min(), np.median(mean), mean.max()))
print("share of changed channel values: min %.4f median %.4f max %.4f" % (frac.min(), np.median(frac), frac.max()))
print("share changed by more than 8/255: min %.5f median %.5f max %.5f" % (big.min(), np.median(big), big.max()))
print("images with mean diff > 1.0:", int((mean > 1.0).sum()), "| > 5.0:", int((mean > 5.0).sum()))
for r in sorted(rows, key=lambda r: -r[3])[:6]:
    print("   largest:", r[0], r[1], "max", r[2], "mean %.3f" % r[3])
