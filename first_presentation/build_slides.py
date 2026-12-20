"""Build the editable deck from the script, December assets and study tables."""

import argparse
import os
import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path
from xml.etree import ElementTree

HERE = Path(__file__).resolve().parent
RUNTIME = Path(os.environ.get("CODEX_RUNTIME", Path.home() / ".cache/codex-runtimes/codex-primary-runtime/dependencies"))


def set_properties(draft, destination):
    """Keep the course project title and author in Office's file properties."""
    title = (HERE / "script.md").read_text().splitlines()[0].removeprefix("# ")
    with zipfile.ZipFile(draft) as src, zipfile.ZipFile(destination, "w") as target:
        for entry in src.infolist():
            content = src.read(entry)
            if entry.filename == "docProps/core.xml":
                props = ElementTree.fromstring(content)
                for field, value in (("title", title), ("creator", "Ömer Faruk Merey"),
                                     ("lastModifiedBy", "Ömer Faruk Merey")):
                    item = props.find("{*}" + field)
                    if item is not None:
                        item.text = value
                ElementTree.register_namespace("dcterms", "http://purl.org/dc/terms/")
                ElementTree.register_namespace("dc", "http://purl.org/dc/elements/1.1/")
                content = ElementTree.tostring(props, encoding="UTF-8", xml_declaration=True)
            target.writestr(entry, content)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "slides.pptx")
    parser.add_argument("--template", type=Path, default=HERE / "slides.pptx")
    args = parser.parse_args()
    node = RUNTIME / "node/bin/node"
    modules = RUNTIME / "node/node_modules"
    if not (modules / "@oai/artifact-tool").is_dir():
        node, modules = shutil.which("node"), HERE / "node_modules"
    if not node or not (modules / "@oai/artifact-tool").is_dir():
        parser.error("Use the Codex runtime or provide Node.js and @oai/artifact-tool in first_presentation/node_modules.")
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as folder:
        stage = Path(folder)
        (stage / "node_modules").symlink_to(modules.resolve(), target_is_directory=True)
        source = stage / "build.mjs"
        shutil.copyfile(HERE / "build_slides.mjs", source)
        draft = stage / "draft.pptx"
        subprocess.run([node, source, HERE, args.template.resolve(), draft], check=True)
        named = stage / "named.pptx"
        set_properties(draft, named)
        # Native chart data is always in the deck. The optional exporter also
        # embeds a worksheet for PowerPoint's Edit Data command.
        if tools := os.environ.get("PRESENTATION_TOOLS"):
            workbook = stage / "with-workbook.pptx"
            subprocess.run([
                RUNTIME / "python/bin/python", Path(tools) / "materialize_literal_chart_workbooks.py",
                named, workbook, "--workspace", stage, "--receipt", stage / "chart.json",
            ], check=True)
            named = workbook
        named.chmod(0o644)
        named.replace(output)
    print(output)


if __name__ == "__main__":
    main()
