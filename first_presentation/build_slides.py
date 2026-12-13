#!/usr/bin/env python3
"""Builds the slides of the first presentation: first_presentation/slides.pptx.

    python3 first_presentation/build_slides.py

Needs python-pptx and Pillow. The pictures are cut from the study's own figures
(results/study) and from images the studies generated (runs/study, which stays on the
laptop) into first_presentation/assets/. When a source is missing, the cut already in
assets/ is used. The speaker notes are the sections of script.md. Every number on the
slides comes from docs/RESULTS.md, docs/ANALYSIS_PLAN.md and research_ideas/; none is
computed here.
"""
from __future__ import annotations

import re
from pathlib import Path

from lxml import etree
from PIL import Image
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION, XL_LEGEND_POSITION
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, MSO_AUTO_SIZE, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
ASSETS = HERE / "assets"
FIGURES = ROOT / "results" / "study"
IMAGES = ROOT / "runs" / "study"
OUT = HERE / "slides.pptx"

# The colours mean the same thing on every slide, as in the study's own charts: orange is
# the bias, blue the full adapter, grey the base model without an adapter.
INK = "17202E"
PAPER = "FFFFFF"
BIAS = "E4572E"
BIAS_LIGHT = "F3A48C"
ADAPTER = "2D6CDF"
BASE = "8D939C"
REST = "6B7280"  # the remainder, a darker grey that reads as text
MUTED = "5A6372"
SOFT = "C9D3E1"  # light text on the dark slides
TINT = "F1F4F8"
LINE = "D9DDE3"
HEAD, BODY = "Georgia", "Arial"
NUM = BODY  # big numbers in Arial: Georgia's old-style figures rise and fall
METHODS = ["LCM-LoRA", "TCD", "PCM", "Hyper-SD", "Flash"]


# ---------------------------------------------------------------- pictures

def asset(name: str, sources: list, make) -> Path:
    """A picture of the slides: cut again from its sources when they are here."""
    path = ASSETS / name
    if all(Path(s).exists() for s in sources):
        ASSETS.mkdir(exist_ok=True)
        make(path)
    elif not path.exists():
        raise FileNotFoundError(f"{name} needs {', '.join(str(s) for s in sources)}")
    return path


def generated(arm: str, i: int) -> Path:
    """Image i of an arm, as a study saved it (COCO caption i, seed 0)."""
    return IMAGES / arm / f"{i:05d}.png"


def photo(arm: str, i: int, name: str) -> Path:
    src = generated(arm, i)
    return asset(name, [src], lambda p: Image.open(src).convert("RGB").save(p, quality=92))


def flat(src: Path, name: str) -> Path:
    def make(path: Path) -> None:
        im = Image.open(src).convert("RGBA")
        out = Image.new("RGB", im.size, "white")
        out.paste(im, mask=im.split()[3])
        out.save(path)
    return asset(name, [src], make)


SD3_TILE, SD3_GAP = 144, 8  # s20_sd3.jpg: tiles of 144 px; columns no adapter, full, rank 1, constant per step, constant


def sd3_grid(name: str) -> Path:
    src = FIGURES / "s20_sd3.jpg"

    def make(path: Path) -> None:
        im, t, g = Image.open(src).convert("RGB"), SD3_TILE, SD3_GAP
        cols, rows = (0, 1, 2, 4), (0, 1, 2)
        out = Image.new("RGB", (len(cols) * t + (len(cols) - 1) * g, len(rows) * t + (len(rows) - 1) * g), "white")
        for i, r in enumerate(rows):
            for j, c in enumerate(cols):
                out.paste(im.crop((c * t, r * t, (c + 1) * t, (r + 1) * t)), (j * (t + g), i * (t + g)))
        out.save(path, quality=92)
    return asset(name, [src], make)


# ---------------------------------------------------------------- drawing

def rgb(h: str) -> RGBColor:
    return RGBColor.from_string(h)


def set_bullet(p, color: str) -> None:
    pPr = p._p.get_or_add_pPr()
    pPr.set("marL", str(Inches(0.26)))
    pPr.set("indent", str(-Inches(0.26)))
    clr = etree.SubElement(pPr, qn("a:buClr"))
    etree.SubElement(clr, qn("a:srgbClr")).set("val", color)
    etree.SubElement(pPr, qn("a:buSzPct")).set("val", "100000")
    etree.SubElement(pPr, qn("a:buFont")).set("typeface", "Arial")
    etree.SubElement(pPr, qn("a:buChar")).set("char", "•")


def together(t: str) -> str:
    """Keeps a range of numbers and a count with its unit on one line."""
    t = re.sub(r"(?<=\d)–(?=\d)", "⁠–⁠", t)
    return t.replace(" × 3 seeds", " × 3 seeds").replace(" × ", " × ")


def fill(tf, paras, size, color, font, bold, align, after=0, bullet=None) -> None:
    """paras: a string, a (text, options) run, or a list of paragraphs, each a string, a run
    or a list of runs. Options: bold, italic, color, size, font, baseline (subscript < 0)."""
    if isinstance(paras, (str, tuple)):
        paras = [paras]
    for k, para in enumerate(paras):
        p = tf.paragraphs[0] if k == 0 else tf.add_paragraph()
        p.alignment = align
        if after:
            p.space_after = Pt(after)
        if bullet:
            set_bullet(p, bullet)
        for run in [para] if isinstance(para, (str, tuple)) else para:
            t, o = (run, {}) if isinstance(run, str) else run
            r = p.add_run()
            r.text = together(t)
            f = r.font
            f.name = o.get("font", font)
            f.size = Pt(o.get("size", size))
            f.bold = o.get("bold", bold)
            f.italic = o.get("italic", False)
            f.color.rgb = rgb(o.get("color", color))
            if "baseline" in o:
                r._r.get_or_add_rPr().set("baseline", str(o["baseline"]))


def text(slide, x, y, w, h, paras, size=16, color=INK, font=BODY, bold=False, align=PP_ALIGN.LEFT,
         anchor=MSO_ANCHOR.TOP, after=0, bullet=None, name=None):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.word_wrap = True
    tf.auto_size = MSO_AUTO_SIZE.NONE
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = anchor
    fill(tf, paras, size, color, font, bold, align, after, bullet)
    if name:
        box.name = name
    return box


def shape(slide, kind, x, y, w, h, color, radius=None, name=None):
    s = slide.shapes.add_shape(kind, Inches(x), Inches(y), Inches(w), Inches(h))
    if radius is not None:
        s.adjustments[0] = radius
    s.fill.solid()
    s.fill.fore_color.rgb = rgb(color)
    s.line.fill.background()
    s.shadow.inherit = False
    if name:
        s.name = name
    return s


def card(slide, x, y, w, h, color=TINT, radius=0.06, name=None):
    return shape(slide, MSO_SHAPE.ROUNDED_RECTANGLE, x, y, w, h, color, radius, name)


def label_in(s, paras, size=14, color=INK, font=BODY, bold=False, align=PP_ALIGN.CENTER, margin=0.08):
    tf = s.text_frame
    tf.word_wrap = True
    tf.auto_size = MSO_AUTO_SIZE.NONE
    tf.margin_left = tf.margin_right = Inches(margin)
    tf.margin_top = tf.margin_bottom = Inches(0.02)
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    fill(tf, paras, size, color, font, bold, align)


def diamond(slide, x, y, size=0.22, color=BIAS):
    return shape(slide, MSO_SHAPE.DIAMOND, x, y, size, size, color)


def badge(slide, x, y, d, label, color=INK):
    s = shape(slide, MSO_SHAPE.OVAL, x, y, d, d, color)
    label_in(s, label, size=int(d * 30), color=PAPER, font=NUM, bold=True, margin=0)
    return s


def picture(slide, path, x, y, w=None, h=None, rounded=True, name=None):
    pic = slide.shapes.add_picture(str(path), Inches(x), Inches(y), Inches(w) if w else None, Inches(h) if h else None)
    if rounded:  # the deck's motif: every picture in a frame with rounded corners
        geom = pic._element.spPr.find(qn("a:prstGeom"))
        geom.set("prst", "roundRect")
        av = geom.find(qn("a:avLst"))
        if av is None:
            av = etree.SubElement(geom, qn("a:avLst"))
        gd = etree.SubElement(av, qn("a:gd"))
        gd.set("name", "adj")
        gd.set("fmla", "val 5000")
    if name:
        pic.name = name
    return pic


def column_chart(slide, x, y, w, h, series, colors, title, name=None):
    data = CategoryChartData()
    data.categories = METHODS
    for label, values in series:
        data.add_series(label, values)
    frame = slide.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(x), Inches(y), Inches(w), Inches(h), data)
    chart = frame.chart
    chart.font.name = BODY
    chart.font.size = Pt(12)
    chart.font.color.rgb = rgb(MUTED)
    chart.has_title = True
    tf = chart.chart_title.text_frame
    tf.text = title
    run = tf.paragraphs[0].runs[0]
    run.font.size, run.font.bold, run.font.name = Pt(14), True, BODY
    run.font.color.rgb = rgb(INK)
    chart.has_legend = True
    chart.legend.position = XL_LEGEND_POSITION.BOTTOM
    chart.legend.include_in_layout = False
    chart.legend.font.size = Pt(12)
    chart.legend.font.color.rgb = rgb(INK)
    plot = chart.plots[0]
    plot.gap_width = 70
    plot.overlap = -6
    plot.vary_by_categories = False
    for s, c in zip(plot.series, colors):
        s.format.fill.solid()
        s.format.fill.fore_color.rgb = rgb(c)
        s.format.line.fill.background()
        s.invert_if_negative = False
    plot.has_data_labels = True
    dl = plot.data_labels
    dl.number_format, dl.number_format_is_linked = "0%", False
    dl.position = XL_LABEL_POSITION.OUTSIDE_END
    dl.font.size = Pt(11)
    dl.font.color.rgb = rgb(INK)
    va = chart.value_axis
    va.minimum_scale, va.maximum_scale, va.major_unit = 0, 1.2, 0.2
    va.has_major_gridlines = True
    va.major_gridlines.format.line.color.rgb = rgb(LINE)
    va.major_gridlines.format.line.width = Pt(0.75)
    va.format.line.fill.background()
    va.tick_labels.number_format, va.tick_labels.number_format_is_linked = "0%", False
    va.tick_labels.font.size = Pt(11)
    va.tick_labels.font.color.rgb = rgb(MUTED)
    ca = chart.category_axis
    ca.tick_labels.font.size = Pt(12)
    ca.tick_labels.font.color.rgb = rgb(INK)
    ca.format.line.color.rgb = rgb(LINE)
    ca.has_major_gridlines = False
    if name:
        frame.name = name
    return frame


# ---------------------------------------------------------------- slides

def new_slide(prs, dark=False):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    bg = slide.background.fill
    bg.solid()
    bg.fore_color.rgb = rgb(INK if dark else PAPER)
    return slide


def heading(slide, title, kicker):
    text(slide, 0.6, 0.45, 12.13, 0.3, kicker.upper(), size=12, bold=True, color=BIAS, name="Kicker")
    text(slide, 0.6, 0.75, 12.13, 0.75, title, size=36, bold=True, font=HEAD, name="Title")


def number(slide, n, dark=False):
    text(slide, 12.13, 7.0, 0.6, 0.25, str(n), size=11, color=SOFT if dark else MUTED, align=PP_ALIGN.RIGHT, name="Slide number")


def slide_title(prs):
    s = new_slide(prs, dark=True)
    text(s, 0.7, 1.45, 6.4, 0.3, "GENERATIVE MODELS FOR MULTIMEDIA · TERM PROJECT", size=12, bold=True, color=BIAS)
    text(s, 0.7, 1.85, 6.4, 1.6, "Few-step adapters are biases in disguise", size=42, bold=True, font=HEAD, color=PAPER)
    text(s, 0.7, 3.6, 6.0, 0.8, "What acceleration LoRAs change inside a diffusion model, and what is left to test", size=18, color=SOFT)
    text(s, 0.7, 5.0, 6.0, 0.35, "Ömer Faruk Merey", size=18, bold=True, color=PAPER)
    text(s, 0.7, 5.4, 6.0, 0.35, "Middle East Technical University · December 2026", size=14, color=SOFT)
    tiles = [("generated", "quality/none_ddim", "title_none.jpg", "base model, 4 steps", SOFT, False),
             ("generated", "quality_necessity/hyper4_b64", "title_bias.jpg", "+ only the adapter's bias", BIAS, True),
             ("generated", "quality/hyper4_full", "title_full.jpg", "+ the full adapter", PAPER, False)]
    x0, t, g = 7.4, 1.7, 0.12
    for k, (_, arm, file, label, color, bold) in enumerate(tiles):
        x = x0 + k * (t + g)
        picture(s, photo(arm, 2, file), x, 2.15, t, t, name=f"Image: {label}")
        text(s, x, 3.98, t, 0.55, label, size=12, color=color, bold=bold, align=PP_ALIGN.CENTER)
    text(s, x0, 4.7, 3 * t + 2 * g, 0.3, "Hyper-SD on Stable Diffusion 1.5 · one caption, one starting noise", size=11, color=SOFT, align=PP_ALIGN.CENTER)
    return s


def slide_setting(prs):
    s = new_slide(prs)
    heading(s, "Few-step adapters make diffusion fast", "Background")
    text(s, 0.6, 1.85, 6.3, 4.6, [
        [("A diffusion model removes noise step by step. ", {"bold": True}), "Stable Diffusion 1.5 takes about 25 steps with guidance: 50 network evaluations per image."],
        [("Few-step distillation teaches it to jump. ", {"bold": True}), "Four steps are enough."],
        [("It is often shipped as a LoRA: ", {"bold": True}), "a low-rank weight change ΔW = B·A on top of the frozen base model."],
        [("Five public methods from separate groups: ", {"bold": True}), "LCM-LoRA, TCD, PCM, Hyper-SD and Flash Diffusion."],
    ], size=16, after=12)
    # A LoRA drawn to scale of its idea: a frozen square W, and a thin B times a flat A beside it.
    label_in(card(s, 0.6, 5.0, 1.35, 1.35, radius=0.08), "W", size=26, font=HEAD, bold=True)
    text(s, 2.05, 5.0, 0.4, 1.35, "+", size=28, bold=True, color=MUTED, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    label_in(shape(s, MSO_SHAPE.RECTANGLE, 2.55, 5.0, 0.32, 1.35, ADAPTER), "B", size=14, color=PAPER, bold=True, margin=0)
    label_in(shape(s, MSO_SHAPE.RECTANGLE, 2.97, 5.0, 1.35, 0.32, ADAPTER), "A", size=14, color=PAPER, bold=True, margin=0)
    text(s, 4.55, 5.0, 2.35, 1.35, "W: the frozen base weights. B·A: the LoRA, rank 64, the part each method trains.",
         size=13, color=MUTED, anchor=MSO_ANCHOR.MIDDLE)
    stats = [("18.7", BASE, "base model, 4 steps, no adapter"),
             ("21.1–21.7", ADAPTER, "with an adapter, 4 steps"),
             ("21.5", INK, "base model, 25 steps with guidance (50 evaluations)")]
    for k, (value, color, label) in enumerate(stats):
        y = 1.85 + k * 1.5
        card(s, 7.3, y, 5.43, 1.32)
        text(s, 7.65, y, 2.55, 1.32, value, size=34, bold=True, font=NUM, color=color, anchor=MSO_ANCHOR.MIDDLE)
        text(s, 10.25, y, 2.3, 1.32, label, size=14, anchor=MSO_ANCHOR.MIDDLE)
    text(s, 7.3, 6.38, 5.43, 0.5, "PickScore, a learned human-preference score · 5,000 COCO captions × 3 seeds", size=11, color=MUTED)
    number(s, 2)
    return s


def slide_question(prs):
    s = new_slide(prs)
    heading(s, "What does the adapter actually change?", "The question")
    cards = [("1", "Weights", "What shape is the change in each layer?", "Singular values and directions of every layer's ΔW"),
             ("2", "Function", "Which part of the change does the work?", "Swap the adapter for simpler forms, generate, score"),
             ("3", "Methods", "Do separate methods write the same change?", "Compare five methods on four base models")]
    w, g = 3.83, 0.32
    for k, (n, head, question, how) in enumerate(cards):
        x = 0.6 + k * (w + g)
        card(s, x, 1.85, w, 3.05)
        badge(s, x + 0.35, 2.2, 0.62, n)
        text(s, x + 0.35, 3.0, w - 0.7, 0.45, head, size=22, bold=True, font=HEAD)
        text(s, x + 0.35, 3.5, w - 0.7, 0.7, question, size=16)
        text(s, x + 0.35, 4.2, w - 0.7, 0.6, how, size=13, color=MUTED)
    card(s, 0.6, 5.25, 12.13, 1.2, color=INK)
    diamond(s, 1.0, 5.72, 0.26)
    text(s, 1.5, 5.25, 10.9, 1.2, [[("Working thesis: ", {"bold": True}), "per layer, a few-step adapter acts as one constant vector added to the layer's output: a bias."]],
         size=19, color=PAPER, anchor=MSO_ANCHOR.MIDDLE)
    number(s, 3)
    return s


def slide_method(prs):
    s = new_slide(prs)
    heading(s, "Taking an adapter apart", "Method")
    text(s, 0.6, 1.8, 6.6, 0.3, "What the adapter adds to a layer's output, split in two", size=14, color=MUTED)
    text(s, 0.6, 2.15, 6.6, 0.6, [[("ΔW·x", {}), (" = ", {}), ("ΔW·E[x]", {"color": BIAS, "bold": True}), (" + ", {}), ("ΔW·(x − E[x])", {"color": REST, "bold": True})]],
         size=24, font=HEAD)
    parts = [(0.6, BIAS, "The bias", "one vector per layer and step, the same for every prompt and position"),
             (3.95, REST, "The remainder", "what can depend on the prompt and on the position")]
    for x, color, head, body in parts:
        card(s, x, 3.0, 3.2, 1.55)
        diamond(s, x + 0.3, 3.3, 0.22, color)
        text(s, x + 0.65, 3.22, 2.3, 0.4, head, size=16, bold=True, color=color)
        text(s, x + 0.3, 3.7, 2.65, 0.8, body, size=13)
    text(s, 0.6, 4.78, 6.6, 0.3, "Forms we compare, all drawn from the same captions and noise", size=14, color=MUTED)
    chips = [("full adapter", ADAPTER, True), ("rank 1: top direction", INK, False), ("one constant per layer", INK, False),
             ("bias alone", BIAS, True), ("adapter without its bias", REST, True), ("controls: flipped, random, shuffled", INK, False)]
    for k, (label, color, bold) in enumerate(chips):
        x, y = 0.6 + (k % 3) * 2.25, 5.15 + (k // 3) * 0.68
        label_in(card(s, x, y, 2.1, 0.55, radius=0.2), label, size=12, color=color, bold=bold)
    box = card(s, 7.55, 1.8, 5.18, 4.55, color=INK)
    box.name = "How every form is scored"
    text(s, 7.95, 2.15, 4.4, 0.45, "How every form is scored", size=20, bold=True, font=HEAD, color=PAPER)
    text(s, 7.95, 2.8, 4.4, 3.4, [
        "Same captions and noise, 4 steps, no guidance",
        "MS-COCO captions: 200 to 5,000, up to three seeds",
        "PickScore, a learned human-preference score; FID and CMMD against real photos",
        "Paired bootstrap 95% intervals over captions",
        "Share of the gain = (form − no adapter) ÷ (full − no adapter)",
    ], size=15, color=PAPER, after=9, bullet=BIAS)
    number(s, 4)
    return s


def slide_direction(prs):
    s = new_slide(prs)
    heading(s, "One direction per layer", "Finding 1")
    stats = [("93–98%", INK, "of each layer's change lies in its strongest direction (nine public LoRAs of rank 64)"),
             ("95–101%", ADAPTER, "of the PickScore gain is kept by that one direction (five methods, 5,000 captions × 3 seeds)"),
             ("≤ 0.05", INK, "PickScore points lost by rank 1 on four methods; 0.20 on Flash Diffusion")]
    w, g = 3.83, 0.32
    for k, (value, color, label) in enumerate(stats):
        x = 0.6 + k * (w + g)
        card(s, x, 1.95, w, 2.45)
        text(s, x + 0.35, 2.25, w - 0.7, 0.85, value, size=44, bold=True, font=NUM, color=color)
        text(s, x + 0.35, 3.2, w - 0.7, 1.1, label, size=15)
    card(s, 0.6, 4.75, 12.13, 1.35)
    sub, sup = {"baseline": -25000}, {"baseline": 30000}
    text(s, 1.1, 4.75, 4.9, 1.35, [[("ΔW", {}), ("  ≈  ", {}), ("σ", {}), ("1", sub), (" u", {}), ("1", sub), (" v", {}), ("1", sub), ("T", sup)]],
         size=30, font=HEAD, anchor=MSO_ANCHOR.MIDDLE)
    text(s, 6.2, 4.75, 6.2, 1.35, "Rank 64 in the file, rank 1 in effect: each layer reads its input along one direction and writes along one direction.",
         size=16, anchor=MSO_ANCHOR.MIDDLE)
    number(s, 5)
    return s


def slide_constant(prs):
    s = new_slide(prs)
    heading(s, "One fixed vector per layer is enough", "Finding 2 · four of five methods")
    cols = [("quality/none_ddim", "no adapter", BASE, False), ("quality/tcd_const", "one constant per layer", BIAS, True), ("quality/tcd_full", "full adapter", ADAPTER, False)]
    t, g = 1.62, 0.1
    for j, (arm, label, color, bold) in enumerate(cols):
        x = 0.6 + j * (t + g)
        text(s, x, 1.55, t, 0.48, label, size=12, color=color, bold=bold, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.BOTTOM)
        for r, i in enumerate((3, 4)):
            picture(s, photo(arm, i, f"tcd_{arm.split('/')[-1]}_{i}.jpg"), x, 2.1 + r * (t + g), t, t, name=f"Image: {label}, caption {i}")
    text(s, 0.6, 5.6, 3 * t + 2 * g, 0.7, "TCD on Stable Diffusion 1.5, 4 steps; same caption and noise in each row. The constant is the same for every prompt, position and step.",
         size=11, color=MUTED)
    column_chart(s, 6.05, 1.7, 6.68, 4.5,
                 [("one constant per layer", [0.96, 1.00, 1.01, 0.99, 0.80]),
                  ("two constants per layer", [1.05, 1.04, 1.05, 1.02, 0.89])],
                 [BIAS, BIAS_LIGHT], "Share of the adapter's gain kept · 5,000 captions × 3 seeds", name="Chart: gain kept by the constants")
    text(s, 6.05, 6.3, 6.68, 0.5, "Two constants: one more where a layer reads the prompt. FID is equal to or lower than the full adapter's on four methods.",
         size=12, align=PP_ALIGN.CENTER)
    number(s, 6)
    return s


def slide_necessity(prs):
    s = new_slide(prs)
    heading(s, "The bias is needed, not only enough", "Finding 3 · pilot, 500 captions")
    column_chart(s, 0.6, 1.7, 7.3, 4.65,
                 [("bias alone, on the base weights", [0.990, 0.977, 0.976, 0.996, 0.946]),
                  ("adapter without its bias", [0.018, 0.081, 0.192, 0.154, 0.019])],
                 [BIAS, BASE], "Share of the adapter's gain kept · means from 64 COCO captions", name="Chart: bias alone and the remainder")
    pics = [("quality_necessity/hyper4_b64", "bias alone", BIAS), ("quality_necessity/hyper4_nc64", "adapter without its bias", REST)]
    t, g = 2.1, 0.23
    for k, (arm, label, color) in enumerate(pics):
        x = 8.3 + k * (t + g)
        text(s, x, 1.72, t, 0.3, label, size=12, bold=True, color=color, align=PP_ALIGN.CENTER)
        picture(s, photo(arm, 0, f"necessity_{arm.split('/')[-1]}.jpg"), x, 2.05, t, t, name=f"Image: {label}")
    text(s, 8.3, 4.4, 2 * t + g, 1.9, [
        "Controls stay below 8%: the bias with its sign flipped, a random vector, constants shuffled between layers.",
        "With the 16 development prompts as means, the remainder keeps 0–12%.",
        "A sixth method, YOSO, behaves the same.",
    ], size=14, after=8, bullet=BIAS)
    text(s, 8.3, 6.38, 2 * t + g, 0.3, "Images: Hyper-SD, same caption and noise", size=11, color=MUTED)
    number(s, 7)
    return s


def slide_agreement(prs):
    s = new_slide(prs)
    heading(s, "Separate methods write related changes", "Finding 4")
    heat = flat(FIGURES / "s1_agreement.png", "agreement.png")
    picture(s, heat, 0.6, 1.6, h=5.25, rounded=False, name="Heat map: agreement between adapters")
    rows = [("0.29–0.76", ADAPTER, "agreement of the strongest directions between methods; random vectors 0.02, style LoRAs 0.02–0.07"),
            ("+0.22 to +0.79", BIAS, "cosine between the methods' biases, with the same sign in 87–99% of layers"),
            ("93–105%", INK, "of a host's gain kept by an adapter built only from the other four methods, on three hosts (71% and 78% on two)")]
    for k, (value, color, label) in enumerate(rows):
        y = 1.75 + k * 1.35
        text(s, 7.35, y, 5.38, 0.5, value, size=28, bold=True, font=NUM, color=color)
        text(s, 7.35, y + 0.58, 5.38, 0.72, label, size=14)
    text(s, 7.35, 5.85, 5.38, 0.9, "The same agreement holds on SDXL, SD3 Medium and FLUX.1-dev. Four of the five methods train the same 278 modules at rank 64: separate groups, related recipes.",
         size=12, color=MUTED)
    number(s, 8)
    return s


def slide_reach(prs):
    s = new_slide(prs)
    heading(s, "Beyond SD 1.5, and beyond speed", "Finding 5")
    grid = sd3_grid("sd3_grid.jpg")
    gx, gy, gw = 1.75, 2.15, 5.3
    pw, ph = Image.open(grid).size
    scale = gw / pw
    tile, gap = SD3_TILE * scale, SD3_GAP * scale
    picture(s, grid, gx, gy, gw, gw * ph / pw, rounded=False, name="Image grid: SD3 Medium")
    for j, label in enumerate(("no adapter", "full adapter", "rank 1", "one constant per layer")):
        color = BIAS if j == 3 else ADAPTER if j == 1 else MUTED
        text(s, gx + j * (tile + gap), 1.62, tile, 0.48, label, size=11, color=color, bold=j == 3, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.BOTTOM)
    for i, label in enumerate(("Hyper-SD", "PCM", "Flash")):
        text(s, 0.6, gy + i * (tile + gap), 1.05, tile, label, size=12, color=MUTED, anchor=MSO_ANCHOR.MIDDLE)
    text(s, 0.6, 6.25, 6.45, 0.35, "SD3 Medium, a transformer with a T5 text encoder, 4 steps", size=11, color=MUTED)
    text(s, 7.5, 1.75, 5.23, 0.45, "Other models", size=20, bold=True, font=HEAD)
    text(s, 7.5, 2.3, 5.23, 2.3, [
        "SDXL: one constant per layer within 0.15 points of the full adapter (LCM, TCD, Hyper-SD, DMD2)",
        "SD3 Medium: rank 1 and the constants hold",
        "Fine-tunes of SD 1.5: constants fitted on the base model keep 90–110% of the gain",
        "FLUX.1-dev: too little room to decide",
    ], size=14, after=7, bullet=BIAS)
    text(s, 7.5, 4.75, 5.23, 0.45, "Strongest for speed adapters", size=20, bold=True, font=HEAD)
    text(s, 7.5, 5.3, 5.23, 1.3, "A style LoRA is mostly its bias too (70–108%), but keeps 17–38% of its effect without it; a few-step adapter keeps 3–12%.",
         size=14)
    number(s, 9)
    return s


def slide_limits(prs):
    s = new_slide(prs)
    heading(s, "What we cannot claim yet", "Limits")
    card(s, 0.6, 1.85, 5.0, 4.1)
    shape(s, MSO_SHAPE.OVAL, 1.0, 2.28, 0.24, 0.24, ADAPTER)
    text(s, 1.4, 2.15, 4.0, 0.5, "Holds so far", size=20, bold=True, font=HEAD)
    text(s, 1.0, 2.85, 4.25, 3.5, [
        "Sufficiency at scale: 5,000 captions × 3 seeds, four of five methods",
        "Rank 1 on all five methods",
        "Agreement between methods, on four base models",
        "Necessity, in pilots of 200 to 500 captions",
    ], size=16, after=16, bullet=ADAPTER)
    card(s, 5.9, 1.85, 6.83, 4.1)
    diamond(s, 6.3, 2.28, 0.24)
    text(s, 6.7, 2.15, 5.7, 0.5, "Open, or not shown", size=20, bold=True, font=HEAD)
    text(s, 6.3, 2.85, 6.1, 3.6, [
        "Same score, not the same images: constants sample more varied images (recall +0.08 to +0.10)",
        "Flash Diffusion: one constant per layer keeps only 80%",
        "Most of the evidence rests on one learned metric, PickScore",
        "Against the guided base model at equal cost: ahead by 0.7–1.3 points at 8 evaluations, level with LCM-LoRA and TCD at 16",
        "How much is distilled guidance, and how much is fewer steps?",
        "November's thresholds were proposed, not agreed in time",
    ], size=15, after=7, bullet=BIAS)
    number(s, 10)
    return s


def slide_plan(prs):
    s = new_slide(prs)
    heading(s, "One last GPU run, read by a fixed plan", "Next")
    steps = [(["Plan agreed", "10 December"], INK), (["Studies 43–62", "49 jobs, coded"], INK), (["One RTX 4090", "≈170–210 GPU hours"], INK),
             (["59 rules", "read by one script"], INK), (["Results frozen", "5 January"], BIAS)]
    for k, (lines, color) in enumerate(steps):
        c = shape(s, MSO_SHAPE.CHEVRON, 0.6 + k * 2.395, 1.75, 2.55, 1.05, color)
        c.adjustments[0] = 0.28
        tf = c.text_frame
        tf.word_wrap = True
        tf.margin_left, tf.margin_right = Inches(0.42), Inches(0.3)
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        fill(tf, [(lines[0], {"bold": True}), lines[1]], 12, PAPER, BODY, False, PP_ALIGN.CENTER)
    card(s, 0.6, 3.15, 5.75, 3.35)
    text(s, 1.0, 3.45, 5.0, 0.45, "The reading, fixed before the run", size=20, bold=True, font=HEAD)
    text(s, 1.0, 4.05, 5.0, 2.35, [
        "PickScore with paired bootstrap 95% intervals",
        "A margin of 0.1 points decides; 0.2 is a sensitivity reading",
        "Two constants per layer is the tested form",
        "A rule holds on at least four of five methods",
        "Captions 5,000–9,999 are used once, for the main test",
    ], size=15, after=6, bullet=BIAS)
    text(s, 6.75, 3.15, 5.98, 0.45, "What the run adds", size=20, bold=True, font=HEAD)
    chips = ["GenEval, HPS v2.1, ImageReward", "Guided samplers at equal cost", "Guidance against fewer steps", "SDXL, SD3 and SD3.5",
             "LoRAs trained here, same recipe", "A bias trained with LCM's loss", "Calibration with a planted bias", "Fully fine-tuned students"]
    for k, label in enumerate(chips):
        x, y = 6.75 + (k % 2) * 3.08, 3.75 + (k // 2) * 0.68
        label_in(card(s, x, y, 2.9, 0.52, radius=0.2), label, size=13)
    number(s, 11)
    return s


def slide_decide(prs):
    s = new_slide(prs)
    heading(s, "What the outcomes will decide", "Decisions")
    text(s, 0.6, 1.75, 5.9, 0.45, "The verb, set by the remainder", size=20, bold=True, font=HEAD)
    ladder = [("kept ≤ 25%, upper end ≤ 35%", "act as", BIAS, PAPER), ("kept ≤ 50%", "the main route", BIAS_LIGHT, INK), ("kept > 50%", "only suffices", TINT, INK)]
    for k, (share, verb, color, ink) in enumerate(ladder):
        y = 2.4 + k * 1.0
        card(s, 0.6, y, 5.9, 0.85, color=color, radius=0.15)
        text(s, 0.9, y, 2.95, 0.85, share, size=14, color=ink, anchor=MSO_ANCHOR.MIDDLE)
        text(s, 4.0, y, 2.35, 0.85, verb, size=20, bold=True, font=HEAD, color=ink, anchor=MSO_ANCHOR.MIDDLE)
    text(s, 0.6, 5.38, 5.9, 0.4, "Read on at least four of five methods; a control above 10% leaves it open", size=12, color=MUTED)
    text(s, 6.95, 1.75, 5.78, 0.45, "Three outcomes against the main track", size=19, bold=True, font=HEAD)
    flags = ["The gain is mostly distilled guidance", "Other LoRA families are just as much a bias", "A guided solver comes within 0.2 points at 8 evaluations"]
    for k, flag in enumerate(flags):
        y = 2.4 + k * 0.8
        badge(s, 6.95, y + 0.06, 0.46, str(k + 1))
        text(s, 7.6, y, 5.1, 0.6, flag, size=15, anchor=MSO_ANCHOR.MIDDLE)
    text(s, 6.95, 4.85, 5.78, 0.45, "Two of the three → a workshop and a later venue", size=15, bold=True, color=BIAS)
    card(s, 0.6, 5.88, 12.13, 0.85, color=INK)
    text(s, 1.0, 5.88, 11.4, 0.85, [[("Target: ICML 2027", {"bold": True}), (" · abstract 14 January, paper 22 January · the title follows the outcome: “A bias per layer suffices” or “Few-step LoRAs are biases in disguise”", {})]],
         size=15, color=PAPER, anchor=MSO_ANCHOR.MIDDLE)
    number(s, 12)
    return s


REPO = "https://github.com/OmerFarukMerey/acceleration-adapter-anatomy"
BAND = "243048"  # a step lighter than the dark background


def slide_end(prs):
    s = new_slide(prs, dark=True)
    text(s, 0.7, 0.6, 9.0, 0.8, "Three takeaways", size=40, bold=True, font=HEAD, color=PAPER)
    points = ["Per layer, a few-step adapter is about one direction, and about one fixed vector.",
              "That bias carries nearly all of the gain, and separate methods write related biases.",
              "Guidance or fewer steps, how specific, how general: one pre-registered GPU run decides, with the results frozen on 5 January."]
    for k, point in enumerate(points):
        y = 1.55 + k * 0.95
        text(s, 0.7, y, 0.8, 0.85, str(k + 1), size=40, bold=True, font=NUM, color=BIAS, anchor=MSO_ANCHOR.MIDDLE)
        text(s, 1.6, y, 10.9, 0.85, point, size=20, color=PAPER, anchor=MSO_ANCHOR.MIDDLE)
    text(s, 0.7, 4.5, 6.0, 0.75, "Questions?", size=36, bold=True, font=HEAD, color=PAPER)
    text(s, 0.7, 5.25, 9.0, 0.35, "Ömer Faruk Merey · Generative Models for Multimedia, METU", size=14, color=SOFT)
    # The repository, as a band that opens it when clicked (the text keeps its colours, unlike a linked run).
    band = card(s, 0.7, 5.85, 11.93, 1.05, color=BAND, radius=0.12, name="Repository")
    band.click_action.hyperlink.address = REPO
    text(s, 1.05, 5.85, 2.9, 1.05, "TRACK THE EXPERIMENTS", size=13, bold=True, color=BIAS, anchor=MSO_ANCHOR.MIDDLE)
    link = text(s, 4.0, 6.0, 8.4, 0.45, REPO.removeprefix("https://"), size=18, bold=True, color=PAPER, name="Repository link")
    link.click_action.hyperlink.address = REPO
    text(s, 4.0, 6.45, 8.4, 0.35, "Code, every result so far and the plans; the December run's results will appear here too",
         size=12, color=SOFT)
    return s


# ---------------------------------------------------------------- notes and build

def notes_from_script() -> dict:
    """Slide number -> the spoken text of that slide in script.md, without stage directions."""
    out = {}
    script = (HERE / "script.md").read_text()
    for m in re.finditer(r"^## Slide (\d+):[^\n]*\n(.*?)(?=^## |\Z)", script, re.S | re.M):
        paragraphs = [" ".join(p.split()) for p in m.group(2).strip().split("\n\n")]
        out[int(m.group(1))] = "\n\n".join(p for p in paragraphs if p and not p.startswith("*"))
    return out


def main() -> None:
    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
    prs.core_properties.title = "Few-step adapters are biases in disguise"
    prs.core_properties.author = "Ömer Faruk Merey"
    builders = [slide_title, slide_setting, slide_question, slide_method, slide_direction, slide_constant, slide_necessity,
                slide_agreement, slide_reach, slide_limits, slide_plan, slide_decide, slide_end]
    notes = notes_from_script()
    for k, build in enumerate(builders, start=1):
        slide = build(prs)
        if k in notes:
            slide.notes_slide.notes_text_frame.text = notes[k]
    missing = sorted(set(range(1, len(builders) + 1)) - set(notes))
    if missing:
        print("no speaker notes for slides", missing)
    prs.save(OUT)
    print(f"{OUT} written: {len(builders)} slides")


if __name__ == "__main__":
    main()
