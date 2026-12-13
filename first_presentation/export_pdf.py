#!/usr/bin/env python3
"""Turns first_presentation/slides.pptx into slides.pdf with headless Google Chrome.

    python3 first_presentation/export_pdf.py

No Office program is needed. The deck is read with python-pptx and every slide is written
as a page of absolutely placed HTML: text boxes, the shapes this deck uses (rectangles,
rounded rectangles, ovals, diamonds, chevrons), pictures, and its clustered column charts
as SVG. Chrome prints that page in headless mode, with a profile of its own, in a temporary
folder; the PDF is then copied next to the deck. Text is set by Chrome with the same fonts,
so line breaks can differ slightly from PowerPoint's or Keynote's.
"""
from __future__ import annotations

import html
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from pptx import Presentation
from pptx.enum.shapes import MSO_SHAPE, MSO_SHAPE_TYPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn

HERE = Path(__file__).resolve().parent
DECK, OUT = HERE / "slides.pptx", HERE / "slides.pdf"
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
EMU = 914400
LINE = 1.15  # PowerPoint's single line spacing for Arial and Georgia, as a multiple of the size
ALIGN = {PP_ALIGN.CENTER: "center", PP_ALIGN.RIGHT: "right", PP_ALIGN.JUSTIFY: "justify"}
ANCHOR = {MSO_ANCHOR.MIDDLE: "center", MSO_ANCHOR.BOTTOM: "flex-end"}


def inch(emu) -> float:
    return (emu or 0) / EMU


def hexcolor(fill) -> str | None:
    try:
        return "#" + str(fill.fore_color.rgb) if fill.type == 1 else None
    except (AttributeError, TypeError):
        return None


def run_html(r) -> str:
    f = r.font
    size = f.size.pt if f.size else 18
    style = [f"font-family:'{f.name or 'Arial'}'", f"font-size:{size}pt", f"font-weight:{700 if f.bold else 400}"]
    if f.italic:
        style.append("font-style:italic")
    try:
        style.append(f"color:#{f.color.rgb}")
    except AttributeError:
        pass
    rPr = r._r.rPr
    baseline = int(rPr.get("baseline", "0")) if rPr is not None else 0
    if baseline:
        style += [f"font-size:{size * 0.7:.1f}pt", f"vertical-align:{'sub' if baseline < 0 else 'super'}"]
    return f"<span style=\"{';'.join(style)}\">{html.escape(r.text)}</span>"


def frame_html(tf, x, y, w, h) -> str:
    """A text frame as a box at (x, y) of size (w, h) in inches."""
    margins = [inch(m) if m is not None else d for m, d in ((tf.margin_top, 0.05), (tf.margin_right, 0.1), (tf.margin_bottom, 0.05), (tf.margin_left, 0.1))]
    paras = []
    for p in tf.paragraphs:
        if not p.runs:
            continue
        sizes = [r.font.size.pt for r in p.runs if r.font.size] or [18]
        after = p.space_after.pt if p.space_after is not None else 0
        style = [f"margin:0 0 {after}pt 0", f"text-align:{ALIGN.get(p.alignment, 'left')}", f"line-height:{LINE * max(sizes):.1f}pt"]
        pPr = p._p.pPr
        bullet = ""
        if pPr is not None and pPr.find(qn("a:buChar")) is not None:
            clr = pPr.find(qn("a:buClr"))
            color = clr[0].get("val") if clr is not None and len(clr) else "000000"
            style += ["position:relative", f"padding-left:{inch(int(pPr.get('marL', '0'))):.3f}in"]
            bullet = f"<span style=\"position:absolute;left:0;color:#{color};font-family:Arial;font-size:{max(sizes)}pt\">•</span>"
        paras.append(f"<p style=\"{';'.join(style)}\">{bullet}{''.join(run_html(r) for r in p.runs)}</p>")
    box = (f"position:absolute;left:{x:.3f}in;top:{y:.3f}in;width:{w:.3f}in;height:{h:.3f}in;display:flex;flex-direction:column;"
           f"justify-content:{ANCHOR.get(tf.vertical_anchor, 'flex-start')};padding:{margins[0]:.3f}in {margins[1]:.3f}in {margins[2]:.3f}in {margins[3]:.3f}in")
    return f"<div style=\"{box}\">{''.join(paras)}</div>"


def shape_html(sh, x, y, w, h) -> str:
    color = hexcolor(sh.fill) or "transparent"
    kind = sh.auto_shape_type
    style = f"position:absolute;left:{x:.3f}in;top:{y:.3f}in;width:{w:.3f}in;height:{h:.3f}in;background:{color}"
    if kind == MSO_SHAPE.ROUNDED_RECTANGLE:
        style += f";border-radius:{sh.adjustments[0] * min(w, h):.3f}in"
    elif kind == MSO_SHAPE.OVAL:
        style += ";border-radius:50%"
    elif kind == MSO_SHAPE.DIAMOND:
        style += ";clip-path:polygon(50% 0,100% 50%,50% 100%,0 50%)"
    elif kind == MSO_SHAPE.CHEVRON:
        d = sh.adjustments[0] * min(w, h)
        style += f";clip-path:polygon(0 0,{w - d:.3f}in 0,100% 50%,{w - d:.3f}in 100%,0 100%,{d:.3f}in 50%)"
    out = f"<div style=\"{style}\"></div>"
    if sh.has_text_frame and sh.text_frame.text.strip():
        out += frame_html(sh.text_frame, x, y, w, h)
    return out


def picture_html(sh, x, y, w, h, folder: Path, n: int) -> str:
    path = folder / f"picture{n}.{sh.image.ext}"
    path.write_bytes(sh.image.blob)
    geom = sh._element.spPr.find(qn("a:prstGeom"))
    radius = 0.0
    if geom is not None and geom.get("prst") == "roundRect":
        gd = geom.find(qn("a:avLst") + "/" + qn("a:gd"))
        radius = (int(gd.get("fmla").split()[-1]) / 100000 if gd is not None else 0.16667) * min(w, h)
    return f"<img src=\"{path.name}\" style=\"position:absolute;left:{x:.3f}in;top:{y:.3f}in;width:{w:.3f}in;height:{h:.3f}in;border-radius:{radius:.3f}in\">"


def chart_html(chart, x, y, w, h) -> str:
    """A clustered column chart as SVG, in points (72 to the inch), laid out like the deck's."""
    W, H = w * 72, h * 72
    plot = chart.plots[0]
    cats = list(plot.categories)
    series = [(s.name, list(s.values), "#" + str(s.format.fill.fore_color.rgb)) for s in plot.series]
    va = chart.value_axis
    vmin, vmax, step = va.minimum_scale or 0, va.maximum_scale or 1, va.major_unit or 0.2
    left, right, top, bottom = 44, W - 10, 40, H - 62
    parts = [f"<svg xmlns='http://www.w3.org/2000/svg' style='position:absolute;left:{x:.3f}in;top:{y:.3f}in' width='{w:.3f}in' height='{h:.3f}in' viewBox='0 0 {W:.1f} {H:.1f}' font-family='Arial'>"]
    title = chart.chart_title.text_frame.text if chart.has_title else ""
    parts.append(f"<text x='{W / 2:.1f}' y='22' text-anchor='middle' font-size='14' font-weight='700' fill='#17202E'>{html.escape(title)}</text>")
    k = 0
    while vmin + k * step <= vmax + 1e-9:
        v = vmin + k * step
        yy = bottom - (bottom - top) * (v - vmin) / (vmax - vmin)
        parts.append(f"<line x1='{left}' x2='{right:.1f}' y1='{yy:.1f}' y2='{yy:.1f}' stroke='#D9DDE3' stroke-width='0.75'/>")
        parts.append(f"<text x='{left - 6}' y='{yy + 4:.1f}' text-anchor='end' font-size='11' fill='#5A6372'>{v:.0%}</text>")
        k += 1
    m, slot = len(series), (right - left) / len(cats)
    gap, overlap = (plot.gap_width or 150) / 100, -(plot.overlap or 0) / 100
    bar = slot / (m + gap + (m - 1) * overlap)
    for i, cat in enumerate(cats):
        x0 = left + i * slot + bar * gap / 2
        for j, (_, values, color) in enumerate(series):
            v = values[i]
            bx = x0 + j * bar * (1 + overlap)
            by = bottom - (bottom - top) * (v - vmin) / (vmax - vmin)
            parts.append(f"<rect x='{bx:.1f}' y='{by:.1f}' width='{bar:.1f}' height='{bottom - by:.1f}' fill='{color}'/>")
            parts.append(f"<text x='{bx + bar / 2:.1f}' y='{by - 4:.1f}' text-anchor='middle' font-size='11' fill='#17202E'>{v:.0%}</text>")
        parts.append(f"<text x='{left + (i + 0.5) * slot:.1f}' y='{bottom + 17:.1f}' text-anchor='middle' font-size='12' fill='#17202E'>{html.escape(str(cat))}</text>")
    parts.append(f"<line x1='{left}' x2='{right:.1f}' y1='{bottom:.1f}' y2='{bottom:.1f}' stroke='#D9DDE3' stroke-width='1'/>")
    # The legend, centred under the categories.
    widths = [12 + 6 + 6.2 * len(name) + 16 for name, _, _ in series]
    lx = (W - sum(widths)) / 2
    for (name, _, color), wd in zip(series, widths):
        parts.append(f"<rect x='{lx:.1f}' y='{H - 22:.1f}' width='10' height='10' fill='{color}'/>")
        parts.append(f"<text x='{lx + 16:.1f}' y='{H - 13:.1f}' font-size='12' fill='#17202E'>{html.escape(name)}</text>")
        lx += wd
    parts.append("</svg>")
    return "".join(parts)


def page(slide, folder: Path, counter: list) -> str:
    bg = hexcolor(slide.background.fill) or "#FFFFFF"
    items = []
    for sh in slide.shapes:
        x, y, w, h = inch(sh.left), inch(sh.top), inch(sh.width), inch(sh.height)
        if sh.shape_type == MSO_SHAPE_TYPE.PICTURE:
            counter[0] += 1
            items.append(picture_html(sh, x, y, w, h, folder, counter[0]))
        elif getattr(sh, "has_chart", False) and sh.has_chart:
            items.append(chart_html(sh.chart, x, y, w, h))
        elif sh.shape_type == MSO_SHAPE_TYPE.AUTO_SHAPE:
            items.append(shape_html(sh, x, y, w, h))
        elif sh.has_text_frame and sh.text_frame.text.strip():
            items.append(frame_html(sh.text_frame, x, y, w, h))
    # A shape that opens a link when clicked keeps it in the PDF: a link over its area, drawn last.
    for sh in slide.shapes:
        try:
            url = sh.click_action.hyperlink.address
        except (AttributeError, KeyError):
            url = None
        if url:
            items.append(f"<a href=\"{html.escape(url)}\" style=\"position:absolute;display:block;left:{inch(sh.left):.3f}in;top:{inch(sh.top):.3f}in;"
                         f"width:{inch(sh.width):.3f}in;height:{inch(sh.height):.3f}in\"></a>")
    return f"<section class='slide' style='background:{bg}'>{''.join(items)}</section>"


def main() -> None:
    if not Path(CHROME).exists():
        sys.exit(f"Google Chrome is not at {CHROME}; export the PDF from PowerPoint or Keynote instead")
    prs = Presentation(DECK)
    W, H = inch(prs.slide_width), inch(prs.slide_height)
    with tempfile.TemporaryDirectory(prefix="slides_pdf_") as tmp:
        folder = Path(tmp)
        counter = [0]
        pages = "".join(page(s, folder, counter) for s in prs.slides)
        css = (f"@page{{size:{W:.3f}in {H:.3f}in;margin:0}}*{{box-sizing:border-box}}html,body{{margin:0;padding:0}}"
               f".slide{{position:relative;width:{W:.3f}in;height:{H:.3f}in;overflow:hidden;break-after:page;"
               "-webkit-print-color-adjust:exact;print-color-adjust:exact}.slide:last-child{break-after:auto}")
        (folder / "slides.html").write_text(f"<!doctype html><html><head><meta charset='utf-8'><style>{css}</style></head><body>{pages}</body></html>")
        pdf = folder / "slides.pdf"
        cmd = [CHROME, "--headless=new", "--disable-gpu", "--no-first-run", "--no-default-browser-check", "--disable-extensions",
               f"--user-data-dir={folder / 'profile'}", "--no-pdf-header-footer", "--print-to-pdf-no-header", "--virtual-time-budget=10000",
               f"--print-to-pdf={pdf}", (folder / "slides.html").as_uri()]
        subprocess.run(cmd, check=True, capture_output=True, timeout=180)
        shutil.copyfile(pdf, OUT)
    print(f"{OUT} written: {len(prs.slides)} pages")


if __name__ == "__main__":
    main()
