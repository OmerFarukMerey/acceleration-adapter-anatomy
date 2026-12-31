# Read-only: compare the stored scores and detector labels of the two executions, row by row.
# Usage: compare_scores.py FIRST_REAL_ROOT SECOND_REAL_ROOT
import json, os, sys, collections

first, second = sys.argv[1], sys.argv[2]
ARMS = ["B", "F", "M", "WL", "WF", "AL", "AF", "WN", "AN", "R"]
out = {}
for host in ("stepx4", "turbo4"):
    a_dir = f"{first}/confirmation/{host}/metrics"
    b_dir = f"{second}/confirmation/{host}/metrics"
    names = sorted(os.listdir(b_dir))
    assert names == sorted(os.listdir(a_dir)), "metric file sets differ"
    rows = pick_diff = dino_diff = emb_diff = sem_diff = 0
    max_pick = max_dino = 0.0
    bad_batches = set()
    by_arm = collections.Counter()
    for name in names:
        ra = json.load(open(f"{a_dir}/{name}"))["body"]["metrics"]
        rb = json.load(open(f"{b_dir}/{name}"))["body"]["metrics"]
        assert len(ra) == len(rb)
        start = int(name.split(".")[0])
        for k, (x, y) in enumerate(zip(ra, rb)):
            rows += 1
            changed = False
            if x["pick"] != y["pick"]:
                pick_diff += 1; changed = True
                max_pick = max(max_pick, abs(x["pick"] - y["pick"]))
            if x["dino"] != y["dino"]:
                dino_diff += 1; changed = True
                max_dino = max(max_dino, abs(x["dino"] - y["dino"]))
            if x["dino_embedding"] != y["dino_embedding"]:
                emb_diff += 1; changed = True
            if (x["semantic"], x["foil_hit"]) != (y["semantic"], y["foil_hit"]):
                sem_diff += 1
            if changed:
                bad_batches.add(name)
                by_arm[ARMS[(start + k) % 10]] += 1
    la = json.load(open(f"{first}/confirmation/{host}/labels.json"))["body"]["labels"]
    lb = json.load(open(f"{second}/confirmation/{host}/labels.json"))["body"]["labels"]
    lab = [i for i, (x, y) in enumerate(zip(la, lb)) if x != y]
    out[host] = {
        "rows": rows, "pick_different": pick_diff, "dino_different": dino_diff,
        "dino_embedding_different": emb_diff, "semantic_fields_different": sem_diff,
        "max_abs_pick_difference": max_pick, "max_abs_dino_difference": max_dino,
        "batches_with_a_score_difference": len(bad_batches), "score_differences_by_arm": dict(by_arm),
        "labels": len(lb), "labels_different": len(lab),
        "label_changes": [[i, ARMS[i % 10], la[i], lb[i]] for i in lab[:40]],
    }
print(json.dumps(out, indent=1))
