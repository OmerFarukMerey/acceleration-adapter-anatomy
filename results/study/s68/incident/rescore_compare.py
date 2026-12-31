# Read-only: score every batch of one panel again (pinned to healthy cores by the caller) and compare with the stored values.
import os
os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
import base64, glob, json, sys
sys.path[:0] = ["/workspace/aaa/scripts/study/s68", "/workspace/aaa/scripts/study", "/workspace/aaa/scripts"]
import numpy as np
from s64_metrics import Scorer
from s68_plan import arms, BATCH
root = "/workspace/aaa/runs/direction-study/s68-v1/real"
host = sys.argv[1]
print("affinity", sorted(os.sched_getaffinity(0)), flush=True)
design = json.load(open(f"{root}/design.json"))
design = design.get("body", design)
cases = [r for r in design["confirmation"]["cases"] if r["host"] == host]
A = arms(host)
rows = [dict(**c, arm=a, image=f"{root}/confirmation/{host}/images/{c['id']}/{a}.png",
             full_image=f"{root}/confirmation/{host}/images/{c['id']}/F.png") for c in cases for a in A]
stored = []
for f in sorted(glob.glob(f"{root}/confirmation/{host}/metrics/*.json")):
    stored.extend(json.load(open(f))["body"]["metrics"])
assert len(rows) == len(stored) == 5120
scorer = Scorer("cuda", batch_size=BATCH)
out = {"host": host, "batches": []}
for j in range(0, len(rows), BATCH):
    res = scorer.score(rows[j : j + BATCH])
    same = sum(o["dino_embedding"] == stored[j + k]["dino_embedding"] for k, o in enumerate(res))
    dd = [abs(o["dino"] - stored[j + k]["dino"]) for k, o in enumerate(res)]
    dp = [abs(o["pick"] - stored[j + k]["pick"]) for k, o in enumerate(res)]
    out["batches"].append(dict(j=j, same=same, dino=max(dd), pick=max(dp), dino_rows=dd, pick_rows=dp))
    if same != BATCH or max(dp) > 2e-3:
        print("batch", j, "identical embeddings", same, "/8", "max dino diff %.2e" % max(dd), "max pick diff %.2e" % max(dp), flush=True)
b = out["batches"]
print(host, "batches", len(b), "| with a non-identical embedding:", sum(x["same"] != BATCH for x in b),
      "| rows dino diff > 1e-6:", sum(d > 1e-6 for x in b for d in x["dino_rows"]),
      "| rows pick diff > 2e-3:", sum(d > 2e-3 for x in b for d in x["pick_rows"]),
      "| max pick diff in identical batches %.2e" % max([x["pick"] for x in b if x["same"] == BATCH] or [0]), flush=True)
json.dump(out, open(f"/workspace/logs/rescore_compare_{host}_{sys.argv[2]}.json", "w"))
