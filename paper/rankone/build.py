"""Offline, version-specific build and checks for the rank-one manuscript."""

from __future__ import annotations
import argparse
import csv
from hashlib import sha256
import io
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OLD = HERE.parent / "workshop"
WORK = ROOT / "runs/rankone"
OUT = ROOT / "output/pdf"
TITLE = "Weight-Space Truncation Can Miss Effective Directions in Diffusion Acceleration LoRAs"
NAMES = {"main": "rankone", "short": "rankone-short", "preprint": "rankone-private"}
BANNED = re.compile(
    r"merey|omerfaruk|middle east technical|@gmail|acceleration-adapter-anatomy"
    r"|/users/|/home/|/private/|/workspace/|runs/pod|file://",
    re.I,
)
TEMPLATE = [
    "icml2027.sty",
    "icml2027.bst",
    "fancyhdr.sty",
    "algorithm.sty",
    "algorithmic.sty",
]
PUBLIC = [
    "main.tex",
    "short.tex",
    "appendix.tex",
    "references.bib",
    "generated.tex",
    "legacy.tex",
    "index.tex",
]
PAGES = {"main": 16, "short": 6, "preprint": 16}


def require(ok, label):
    if not ok:
        raise ValueError(f"Revision check failed: {label}")


def packet():
    """Explicit allowlist, also used to stage the anonymous builds."""
    files = {name: HERE / name for name in PUBLIC}
    files.update({name: OLD / name for name in TEMPLATE})
    for host in ("stepx4", "turbo4"):
        for key in ("base", "full", "mean", "rank1", "rank1_mean"):
            f = f"figures/{host}-{key}.png"
            files[f] = OLD / f
    for key in ("B", "F", "M", "WL", "WF", "AL", "AF", "WN", "AN", "R"):
        f = "figures/" + key + ".png"
        files[f] = HERE / f
    files["figures/axes.pdf"] = HERE / "axes.pdf"
    return files


def source_check(files):
    for name, path in files.items():
        content = path.read_bytes()
        require(content and not BANNED.search(content.decode("latin1")), name)
        if path.suffix == ".png":
            from PIL import Image

            with Image.open(path) as image:
                require(
                    image.size == (512, 512) and not image.getexif() and not image.text,
                    name,
                )
    full = "\n".join(
        files[k].read_text() for k in ("main.tex", "appendix.tex", "index.tex")
    )
    abstract = full.split(r"\begin{abstract}")[1].split(r"\end{abstract}")[0]
    require(130 <= len(abstract.split()) <= 160, "abstract length")
    require(
        rf"\newcommand{{\papertitle}}{{{TITLE}}}" in full
        and rf"\icmltitlerunning{{{TITLE}}}" in full
        and "sole primary endpoint is native StepX AN minus WN" in full,
        "title or primary endpoint",
    )
    labels = re.findall(r"\\label\{((?:tab|fig):[^}]+)\}", full)
    require(
        len(labels) == len(set(labels)) == 15
        and sum(k.startswith("fig:") for k in labels) == 4,
        "11 tables and 4 figures",
    )
    require(
        set(labels) == set(re.findall(r"\\ref\{((?:tab|fig):[^}]+)\}", full)),
        "float references",
    )
    cited = [
        key
        for group in re.findall(r"\\cite[pt]\{([^}]+)\}", full)
        for key in group.split(",")
    ]
    bib = re.findall(r"^@\w+\{([^,]+),", files["references.bib"].read_text(), re.M)
    require(
        len(set(bib)) == len(bib) and set(cited) == set(bib), "bibliography coverage"
    )
    require(
        {
            "meral",
            "wadicvpr",
            "wadiext",
            "xsp",
            "chavan",
            "elasticrank",
            "slimdiff",
            "rediverse",
            "reseed",
            "squeeze",
        }.issubset(cited),
        "closest comparisons",
    )
    print(
        f"{len(abstract.split())} abstract words, {len(labels)} referenced floats, {len(bib)} references"
    )


def zip_bytes(files):
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w") as z:
        for name, path in sorted(files.items()):
            z.writestr(
                zipfile.ZipInfo(name),
                path.read_bytes(),
                compress_type=zipfile.ZIP_DEFLATED,
            )
    return stream.getvalue()


def capture(*args):
    return subprocess.check_output(args, text=True)


def check_pdf(build, name):
    pdf = build / f"{name}.pdf"
    info = capture("pdfinfo", pdf)
    links = capture("pdfinfo", "-url", pdf)
    fonts = capture("pdffonts", pdf)
    content = capture("pdftotext", "-layout", pdf, "-")
    pages = content.rstrip("\f\n").split("\f")
    log = "\n".join((build / f"{name}.{ext}").read_text() for ext in ["log", "blg"])
    require(
        not re.search(
            r"overfull|missing character|undefined (references|citations)"
            r"|(?:citation|reference).*undefined|^Warning--|multiply defined",
            log,
            re.I | re.M,
        ),
        f"{name} TeX/BibTeX warnings",
    )
    require(
        not re.search(r"Title Suppressed|layout violates|\?\?|�", content),
        name + " text",
    )
    require(
        not re.search(r"Type 3|\bno\s+(?:yes|no)\s+(?:yes|no)\s+\d", fonts),
        name + " fonts",
    )
    require(TITLE in info and len(pages) == PAGES[name], name + " title or length")
    for page, header in enumerate(
        [
            "Abstract",
            "A controlled test",
            "Which direction preserves",
            "Limits and conclusion",
            "AI Disclosure Statement",
        ]
    ):
        require(header in pages[page], name + " page " + str(page + 1))
    require(
        TITLE in " ".join(re.sub(r"(?m)^\s*\d{3}\s+", "", pages[0]).split()),
        name + " printed title",
    )
    require(
        all(TITLE in " ".join(p.split()) for p in pages[1:]),
        name + " running title",
    )
    require(
        all(
            token in pages[0]
            for token in ("1200000000", "Weight (WN)", "Calibration (AN)")
        )
        and "Figure 2." in pages[2]
        and "References" in pages[4]
        and "Impact Statement" in pages[4]
        and "minimum useful" in pages[3],
        name + " main text, examples or disclosures",
    )
    if name != "short":
        for i, label in enumerate(
            [
                "A. The locked",
                "A.1. Paired",
                "B. What survives",
                "C. Donor",
                "D. From the earlier",
                "E. Which geometry",
                "F. Studies",
                "G. Studies",
                "H. Studies",
            ],
            start=7,
        ):
            require(label in pages[i], f"{name} appendix {i + 1}")
        ids = re.findall(r"^\s*(?:\d+\s+)?S(\d+)\.", "\n".join(pages[13:]), re.M)
        require(list(map(int, ids)) == list(range(1, 68)), "S1–67")
    if name != "preprint":
        require(re.search("^Author: +Anonymous Authors$", info, re.M), name + " author")
        require(
            not BANNED.search(
                info + links + content + pdf.read_bytes().decode("latin1")
            ),
            name + " identity",
        )
        for url in re.findall(r"Annotation\s+(\S+)", links):
            require(
                url.startswith(("https://arxiv.org/abs/", "https://huggingface.co/")),
                url,
            )
        require("Anonymous Authors" in pages[0], name + " byline")
    else:
        require(
            "Ömer Faruk Merey" in info
            and "Ömer Faruk Merey" in pages[0]
            and "Middle East Technical University" in " ".join(pages[0].split())
            and "Ankara" in pages[0]
            and "Türkiye" in pages[0]
            and "mereyomerfaruk@gmail.com" in pages[0],
            "private byline",
        )
    for token in [
        "2.9644",
        "2.7795",
        "3.1510",
        "4,480",
        "128/128",
        "510/512",
        "340/448",
        "111/448",
        "355/448",
        "51.12",
        "45.31",
        "56.92",
        "3.35",
        "8.48",
        "1.56",
        "0.0133",
        "0.0074",
        "0.0334",
        "0.514",
        "0.461",
        "0.569",
        "0.392",
        "12.08%",
    ]:
        require(token in "".join(pages[:4]), name + " estimate " + token)
    # Physical crop check including review line numbers. Visual inspection is separate.
    boxes = capture("pdftotext", "-bbox", pdf, "-")
    bounds = re.findall(
        r'<word xMin="(.*?)" yMin="(.*?)" xMax="(.*?)" yMax="(.*?)"', boxes
    )
    require(len(bounds) > 1500, name + " text extraction")
    for box in bounds:
        x, y, x2, y2 = map(float, box)
        require(0 < x <= x2 < 612 and 0 < y <= y2 < 792, (name, box))
    print(
        name,
        len(pages),
        "pages,",
        log.count("Underfull"),
        "loose lines,",
        sha256(pdf.read_bytes()).hexdigest(),
    )


def verify_history():
    """Check specific source versions, without requiring Git history for a normal build."""
    with (HERE / "claims.csv").open() as stream:
        items = {
            (r["summary_revision"], r["source"], r["source_sha256"])
            for r in csv.DictReader(stream)
        }
    tracked = 0
    for revision, source, digest in sorted(items):
        if re.fullmatch(r"[0-9a-f]{40}", revision):
            data = subprocess.check_output(
                ["git", "show", revision + ":" + source], cwd=ROOT
            )
            tracked += 1
        else:
            require(revision.startswith("local extract"), revision)
            data = (ROOT / source).read_bytes()
        require(sha256(data).hexdigest() == digest, (source, revision))
    print(
        f"Verified {tracked} historical file versions and {len(items) - tracked} local extracts"
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--regenerate",
        action="store_true",
        help="rebuild derived files in this revision only",
    )
    p.add_argument(
        "--render",
        action="store_true",
        help="also save Poppler previews of all three PDFs",
    )
    p.add_argument(
        "--check-source", action="store_true", help="only check anonymous inputs"
    )
    p.add_argument(
        "--history",
        action="store_true",
        help="also compare ledger inputs to local Git objects",
    )
    opt = p.parse_args()
    files = packet()
    if opt.check_source:
        source_check(files)
        return
    WORK.mkdir(parents=True, exist_ok=True)
    os.environ.update(
        PYTHONDONTWRITEBYTECODE="1",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MPLBACKEND="Agg",
        MPLCONFIGDIR=str(WORK / "mpl"),
        XDG_CACHE_HOME=str(WORK / "cache"),
    )
    subprocess.run(
        [sys.executable, "-B", OLD / "render.py", "--check"], cwd=ROOT, check=True
    )
    for script in ("legacy.py", "index67.py", "derive.py", "ledger.py"):
        subprocess.run(
            [
                sys.executable,
                "-B",
                HERE / script,
                *([] if opt.regenerate else ["--check"]),
            ],
            cwd=ROOT,
            check=True,
        )
    if opt.history:
        verify_history()
    source_check(files)
    archive = zip_bytes(files)
    bundle = os.getenv("TECTONIC_BUNDLE")
    local = ROOT / "runs/workshop-icml/cached"
    if not bundle and (local / "SHA256SUM").exists():
        bundle = str(local)
    options = ["--bundle", str(Path(bundle).resolve())] if bundle else []
    build = WORK / "build"
    build.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=WORK) as scratch:
        src = Path(scratch)
        with zipfile.ZipFile(io.BytesIO(archive)) as z:
            z.extractall(src)
        for name in NAMES:
            if name == "preprint":
                shutil.copyfile(HERE / "preprint.tex", src / "preprint.tex")
            with (build / f"{name}.txt").open("w") as log:
                result = subprocess.run(
                    [
                        "tectonic",
                        "--only-cached",
                        *options,
                        "--keep-logs",
                        "--keep-intermediates",
                        "-o",
                        build,
                        name + ".tex",
                    ],
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    cwd=src,
                )
            require(result.returncode == 0, (build / f"{name}.txt").read_text()[-700:])
            check_pdf(build, name)
            if opt.render:
                previews = WORK / "preview"
                previews.mkdir(exist_ok=True)
                subprocess.run(
                    [
                        "pdftoppm",
                        "-r",
                        "110",
                        "-png",
                        build / f"{name}.pdf",
                        previews / name,
                    ],
                    check=True,
                )
    OUT.mkdir(parents=True, exist_ok=True)
    for key, stem in NAMES.items():
        shutil.copyfile(build / f"{key}.pdf", OUT / f"{stem}.pdf")
    (OUT / "rankone-source.zip").write_bytes(archive)
    print("Wrote only rankone exports in output/pdf")


if __name__ == "__main__":
    main()
