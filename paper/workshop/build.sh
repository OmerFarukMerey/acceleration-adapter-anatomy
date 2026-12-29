#!/usr/bin/env bash
# Regenerate workshop figures, check the evidence and build the three PDF variants.
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
python_bin="${PYTHON:-python3}"
out=../../output/pdf
mkdir -p build "$out"
for tool in "$python_bin" tectonic pdfinfo pdftotext pdffonts; do
    command -v "$tool" >/dev/null || { echo "Missing command $tool" >&2; exit 1; }
done

"$python_bin" render.py
"$python_bin" render.py --check

compile_workshop() {
    local name=$1 pages=$2
    shift 2
    echo "Building $name"
    tectonic "$@" --keep-logs --keep-intermediates -o build "$name.tex" > "build/$name.txt" 2>&1 || {
        tail -30 "build/$name.txt" >&2
        exit 1
    }
    if grep -Ei 'Overfull|Missing character|undefined (references|citations)|Citation .*undefined|Reference .*undefined|^Warning--' \
        "build/$name.log" "build/$name.blg"; then
        echo "Review build/$name.log and build/$name.blg" >&2
        exit 1
    fi
    pdfinfo "build/$name.pdf" > "build/$name.info"
    pdftotext -layout "build/$name.pdf" "build/$name.text"
    pdffonts "build/$name.pdf" > "build/$name.fonts"
    if ! grep -Eq "^Pages:[[:space:]]+$pages$" "build/$name.info" ||
       ! pdftotext -f 4 -l 4 "build/$name.pdf" - | grep 'Discussion' >/dev/null ||
       ! pdftotext -f 5 -l 5 "build/$name.pdf" - | grep 'AI Disclosure' >/dev/null ||
       grep -Ei 'Title Suppressed|layout violates|\?\?' "build/$name.text" ||
       grep -E 'Type 3|  no  ' "build/$name.fonts"; then
        echo "Check page breaks, fonts or references in build/$name.pdf" >&2
        exit 1
    fi
    if [[ $name != preprint ]]; then
        grep -Eq '^Author:[[:space:]]+Anonymous' "build/$name.info"
        if grep -Ei 'merey|@gmail|middle east technical|/users/|/home/|acceleration-adapter-anatomy' \
            "build/$name.info" "build/$name.text"; then
            echo "Possible identity leak in $name" >&2
            exit 1
        fi
    fi
    if [[ $name != short ]]; then
        pdftotext -f 12 -layout "build/$name.pdf" - | "$python_bin" -c '
import re, sys
numbers = re.findall(r"^\s*(?:\d+\s+)?S(\d+)\.", sys.stdin.read(), re.M)
if list(map(int, numbers)) != list(range(1, 68)):
    sys.exit("Expected every study from S1 to S67 in order on pages 12–14")
'
    fi
}

compile_workshop main 14 "$@"
compile_workshop short 6 "$@"
compile_workshop preprint 14 "$@"
"$python_bin" package.py --out "$out"
cp build/main.pdf main.pdf
cp build/main.pdf "$out/workshop.pdf"
cp build/short.pdf "$out/workshop-short.pdf"
cp build/preprint.pdf "$out/workshop-preprint.pdf"
echo "Review main.pdf and $out. The preprint identifies the author."
