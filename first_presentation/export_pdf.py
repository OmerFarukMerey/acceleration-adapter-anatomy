"""Render the saved PowerPoint with headless LibreOffice, including its native chart."""

import argparse
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from xml.sax.saxutils import escape

HERE = Path(__file__).resolve().parent
RUNTIME = Path(os.environ.get("CODEX_RUNTIME", Path.home() / ".cache/codex-runtimes/codex-primary-runtime/dependencies"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=HERE / "slides.pptx")
    parser.add_argument("--output", type=Path, default=HERE / "slides.pdf")
    args = parser.parse_args()
    source, output = args.input.resolve(), args.output.resolve()
    candidates = [
        RUNTIME / "bin/override/soffice",
        Path("/Applications/LibreOffice.app/Contents/MacOS/soffice"),
    ]
    office = next((p for p in candidates if p.is_file()), None) or shutil.which("soffice")
    if not office:
        parser.error("Install LibreOffice or set CODEX_RUNTIME to the Codex dependencies directory.")
    if not source.is_file() or source.suffix.lower() != ".pptx" or output.suffix.lower() != ".pdf":
        parser.error("Provide a PowerPoint input file and a PDF output path.")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as folder:
        temp = Path(folder)
        env = os.environ.copy()
        # The bundled headless renderer otherwise misses the macOS supplemental
        # fonts. In particular, the substitute serif can lose the minus sign.
        fonts = Path("/System/Library/Fonts/Supplemental")
        if (fonts / "Georgia.ttf").is_file() and "FONTCONFIG_FILE" not in env:
            config = temp / "fonts.conf"
            config.write_text(
                '<?xml version="1.0"?><fontconfig>'
                f'<dir>{fonts}</dir><dir>/System/Library/Fonts</dir>'
                f'<cachedir>{escape(str(temp / "cache"))}</cachedir></fontconfig>'
            )
            env["FONTCONFIG_FILE"] = str(config)
        subprocess.run([
            office, "-env:UserInstallation=" + (temp / "profile").as_uri(),
            "--headless", "--convert-to", "pdf:impress_pdf_Export", "--outdir", temp, source,
        ], check=True, timeout=120, env=env)
        pdf = temp / (source.stem + ".pdf")
        if not pdf.is_file() or pdf.stat().st_size == 0:
            raise RuntimeError("LibreOffice did not produce a PDF.")
        pdf.replace(output)
    print(output)


if __name__ == "__main__":
    main()
