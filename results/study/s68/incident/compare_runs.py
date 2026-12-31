# Read-only: compare the images of the second execution with the first execution's, file by file.
import hashlib, os, sys
new = "/workspace/aaa/runs/direction-study/s68-v1/real/confirmation"
old = "/workspace/s68-first-run/confirmation"
for host in ("stepx4", "turbo4"):
    n = same = 0
    diff = []
    d = f"{new}/{host}/images"
    if not os.path.isdir(d):
        continue
    for case in sorted(os.listdir(d)):
        for f in sorted(os.listdir(f"{d}/{case}")):
            if not f.endswith(".png"):
                continue
            a = hashlib.sha256(open(f"{d}/{case}/{f}", "rb").read()).hexdigest()
            b = hashlib.sha256(open(f"{old}/{host}/images/{case}/{f}", "rb").read()).hexdigest()
            n += 1
            if a == b:
                same += 1
            else:
                diff.append(f"{case}/{f}")
    print(host, "images compared", n, "| byte-identical to the first run:", same, "| different:", len(diff))
    for x in diff[:int(sys.argv[1]) if len(sys.argv) > 1 else 10]:
        print("   ", x)
