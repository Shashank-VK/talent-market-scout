"""PDF renderer: a four-page, chart-led report built only from one `MarketBrief`.

Every figure on the page comes from a brief field (key_numbers, insights[].metrics, recommendations,
run_notes, hiring_outlook, search_scope, data_source). Numbers are formatted with the Markdown
helpers so the PDF and `brief.md` always agree. Charts are drawn with matplotlib's object API
(no pyplot, so no global backend state; safe inside the web server) and laid out with reportlab.

Pages: 1 cover · 2 the market at a glance · 3 what to post · 4 insights and confidence.
Each page is wrapped in a shrink-to-fit frame, so the report is always exactly four pages; any
chart or section that fails is replaced by a short note rather than raising.
"""

from __future__ import annotations

import io
import logging
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape

import matplotlib
import matplotlib.patches

matplotlib.use("Agg")  # set before anything could import pyplot

from matplotlib import rc_context
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import inch, mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    Flowable,
    Image,
    KeepInFrame,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    TableStyle,
)
from reportlab.platypus import Table as _RLTable


class Table(_RLTable):
    """Left-aligned by default: KeepInFrame's shrink would otherwise centre fixed-width tables."""

    def __init__(self, *args: Any, **kw: Any) -> None:
        kw.setdefault("hAlign", "LEFT")
        super().__init__(*args, **kw)

from scout.render.markdown import (
    DIMENSION_TITLES,
    _currency,
    _place,
    format_count,
    format_metric_value,
    format_money,
    not_enough,
)
from scout.schemas import Insight, MarketBrief, Metric

log = logging.getLogger(__name__)

# ---- palette -----------------------------------------------------------------------------------------
INK = "#141413"
MUTED = "#6b6a64"
ACCENT = "#c96442"
SOFT = "#f6e6df"
GOOD = "#2f7d4f"
MID = "#a3620a"
BAD = "#b3382c"
PANEL = "#f5f4ed"
RULE = "#e3e1d7"
TRACK = "#ebe9e0"
# Ordinal ramp for seniority (one hue, light -> dark) and a neutral for "unspecified".
SENIORITY_RAMP = ["#f0c9b8", "#e09a7c", "#c96442", "#9c4428", "#6b2a16"]
NEUTRAL = "#cfccc0"

OUTLOOK_COLOURS = {"Favourable": GOOD, "Competitive": MID, "Hard to fill": BAD}
CONFIDENCE_COLOURS = {"High": GOOD, "Medium": MID, "Low": BAD}
SENIORITY_ORDER = ("intern", "junior", "mid", "senior", "lead")
EMPLOYER_SUMMARY = ("Direct employers", "Top employer share", "Agency share", "Undisclosed employer share")
SKILL_SUMMARY = ("Postings with text",)
SUPPLY_CAVEAT = "Advertised demand from job postings, not candidate supply."

PAGE_W, PAGE_H = A4
MARGIN_X = 18 * mm
MARGIN_TOP = 16 * mm
MARGIN_BOTTOM = 18 * mm
FRAME_PAD = 6  # reportlab's default frame padding on every side
CONTENT_W = PAGE_W - 2 * MARGIN_X - 2 * FRAME_PAD
CONTENT_H = PAGE_H - MARGIN_TOP - MARGIN_BOTTOM - 2 * FRAME_PAD
CONTENT_W_IN = CONTENT_W / inch
DPI = 200

# ---- fonts -------------------------------------------------------------------------------------------
FONT = "ScoutSans"
FONT_BOLD = "ScoutSans-Bold"
FONT_ITALIC = "ScoutSans-Oblique"
FONT_BOLD_ITALIC = "ScoutSans-BoldOblique"


def _register_fonts() -> None:
    """DejaVu Sans (bundled with matplotlib) covers ₹ € £ ·, which the built-in PDF fonts do not."""
    if FONT in pdfmetrics.getRegisteredFontNames():
        return
    ttf = os.path.join(matplotlib.get_data_path(), "fonts", "ttf")
    pdfmetrics.registerFont(TTFont(FONT, os.path.join(ttf, "DejaVuSans.ttf")))
    pdfmetrics.registerFont(TTFont(FONT_BOLD, os.path.join(ttf, "DejaVuSans-Bold.ttf")))
    pdfmetrics.registerFont(TTFont(FONT_ITALIC, os.path.join(ttf, "DejaVuSans-Oblique.ttf")))
    pdfmetrics.registerFont(TTFont(FONT_BOLD_ITALIC, os.path.join(ttf, "DejaVuSans-BoldOblique.ttf")))
    pdfmetrics.registerFontFamily(FONT, normal=FONT, bold=FONT_BOLD, italic=FONT_ITALIC,
                                  boldItalic=FONT_BOLD_ITALIC)


def _styles() -> dict[str, ParagraphStyle]:
    base = ParagraphStyle("base", fontName=FONT, fontSize=9.5, leading=13.5, textColor=colors.HexColor(INK))

    def s(name: str, **kw: Any) -> ParagraphStyle:
        return ParagraphStyle(name, parent=base, **kw)

    return {
        "body": base,
        "eyebrow": s("eyebrow", fontName=FONT_BOLD, fontSize=8, leading=10, textColor=colors.HexColor(ACCENT)),
        "title": s("title", fontName=FONT_BOLD, fontSize=27, leading=32),
        "place": s("place", fontSize=15, leading=20, textColor=colors.HexColor(MUTED)),
        "meta": s("meta", fontSize=8.5, leading=12, textColor=colors.HexColor(MUTED)),
        "h1": s("h1", fontName=FONT_BOLD, fontSize=17, leading=21),
        "h2": s("h2", fontName=FONT_BOLD, fontSize=11.5, leading=15),
        "h3": s("h3", fontName=FONT_BOLD, fontSize=10.5, leading=13),
        "lead": s("lead", fontSize=11, leading=16.5),
        "small": s("small", fontSize=8.5, leading=11.5, textColor=colors.HexColor(MUTED)),
        "caveat": s("caveat", fontName=FONT_ITALIC, fontSize=8.5, leading=11.5, textColor=colors.HexColor(MUTED)),
        "note": s("note", fontName=FONT_ITALIC, fontSize=9, leading=12.5, textColor=colors.HexColor(MUTED)),
        "badge": s("badge", fontName=FONT_BOLD, fontSize=18, leading=22, textColor=colors.white,
                   alignment=TA_CENTER),
        "badge_kicker": s("badge_kicker", fontName=FONT_BOLD, fontSize=7.5, leading=10,
                          textColor=colors.white, alignment=TA_CENTER),
        "badge_reason": s("badge_reason", fontSize=10.5, leading=15),
        "tile_value": s("tile_value", fontName=FONT_BOLD, fontSize=19, leading=23),
        "tile_value_sm": s("tile_value_sm", fontName=FONT_BOLD, fontSize=15.5, leading=23),
        "tile_sub": s("tile_sub", fontSize=8, leading=10.5, textColor=colors.HexColor(MUTED)),
        "tile_label": s("tile_label", fontName=FONT_BOLD, fontSize=8, leading=10.5,
                        textColor=colors.HexColor(MUTED)),
        "pill": s("pill", fontName=FONT_BOLD, fontSize=7.5, leading=9.5, textColor=colors.white,
                  alignment=TA_CENTER),
        "chip": s("chip", fontName=FONT_BOLD, fontSize=9, leading=11, textColor=colors.HexColor("#7a3418"),
                  alignment=TA_CENTER),
        "big_title": s("big_title", fontName=FONT_BOLD, fontSize=16, leading=20),
        "footer": s("footer", fontSize=7.5, leading=9, textColor=colors.HexColor(MUTED), alignment=TA_LEFT),
    }


def _p(text: str, style: ParagraphStyle) -> Paragraph:
    """Paragraph from plain text (escaped); use `_pm` when the text already holds markup."""
    return Paragraph(escape(str(text)), style)


def _pm(markup: str, style: ParagraphStyle) -> Paragraph:
    return Paragraph(markup, style)


# ---- brief lookups -----------------------------------------------------------------------------------
def _key(brief: MarketBrief, name: str) -> Metric | None:
    return next((m for m in brief.key_numbers if m.name == name), None)


def _insight(brief: MarketBrief, dimension: str) -> Insight | None:
    return next((i for i in brief.insights if i.dimension == dimension), None)


def _num(m: Metric | None) -> float | None:
    if m is None or isinstance(m.value, str):
        return None
    return float(m.value)


def _metric(ins: Insight | None, name: str) -> Metric | None:
    if ins is None:
        return None
    return next((m for m in ins.metrics if m.name == name), None)


def _money_parts(value: float, currency: str | None) -> tuple[str, str]:
    """Split `format_money` into a headline and a sub-line: ("₹6,15,000", "(6.2 L) a year")."""
    text = format_money(value, currency)
    head, _, rest = text.partition(" ")
    return head, (f"{rest} a year" if rest else "a year")


# ---- matplotlib helpers ------------------------------------------------------------------------------
RC = {
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "text.color": INK,
    "axes.labelcolor": MUTED,
    "xtick.color": MUTED,
    "ytick.color": INK,
    "axes.edgecolor": RULE,
    "svg.fonttype": "none",
}


def _new_fig(w_in: float, h_in: float) -> Figure:
    fig = Figure(figsize=(w_in, h_in), dpi=DPI)
    FigureCanvasAgg(fig)
    fig.patch.set_alpha(0)
    return fig


def _clean(ax: Any, *, keep_left: bool = False) -> None:
    for side in ("top", "right", "bottom"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_visible(keep_left)
    if keep_left:
        ax.spines["left"].set_color(RULE)
    ax.tick_params(axis="both", length=0)
    ax.set_xticks([])
    ax.patch.set_alpha(0)


def _png(fig: Figure) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=DPI, transparent=True)
    return buf.getvalue()


def _image(png: bytes, w_in: float, h_in: float) -> Image:
    img = Image(io.BytesIO(png), width=w_in * inch, height=h_in * inch)
    img.hAlign = "LEFT"
    return img


def _hbar(labels: list[str], values: list[float], value_text: list[str], w_in: float, h_in: float, *,
          highlight: set[int] | None = None, xmax: float | None = None, track: bool = False,
          label_width: int = 30) -> bytes:
    """Horizontal bars, largest on top, direct value labels, no axes clutter."""
    with rc_context(RC):
        fig = _new_fig(w_in, h_in)
        ax = fig.add_subplot(111)
        n = len(values)
        y = list(range(n))[::-1]
        top = xmax if xmax is not None else max(values + [1e-9])
        if track:
            ax.barh(y, [top] * n, height=0.62, color=TRACK, zorder=1)
        cols = [ACCENT if highlight is None or i in highlight else "#e2b4a1" for i in range(n)]
        ax.barh(y, values, height=0.62, color=cols, zorder=2)
        for yi, v, t in zip(y, values, value_text, strict=True):
            ax.text(v + top * 0.015, yi, t, va="center", ha="left", fontsize=9, color=INK, zorder=3)
        ax.set_yticks(y)
        ax.set_yticklabels([_trim(lb, label_width) for lb in labels], fontsize=9.5)
        ax.set_xlim(0, top * 1.18)
        ax.set_ylim(-0.6, n - 0.4)
        _clean(ax)
        fig.tight_layout(pad=0.3)
        return _png(fig)


def _trim(text: str, width: int) -> str:
    return text if len(text) <= width else text[: width - 1].rstrip() + "…"


# ---- charts ------------------------------------------------------------------------------------------
def chart_funnel(brief: MarketBrief, w_in: float, h_in: float) -> bytes | None:
    f = brief.run_notes.funnel
    steps = [("Retrieved", f.retrieved), ("Unique", f.unique), ("Screened", f.screened), ("Relevant", f.relevant)]
    if not any(v for _, v in steps):
        return None
    return _hbar([s for s, _ in steps], [float(v) for _, v in steps], [format_count(v) for _, v in steps],
                 w_in, h_in, highlight={3})


def chart_salary(brief: MarketBrief, w_in: float, h_in: float) -> bytes | None:
    band = brief.recommendations.recommended_salary_band
    if band is None:
        return None
    lo, mid, hi, cur = band.p25, band.median, band.p75, band.currency
    span = max(hi - lo, abs(mid) * 0.1, 1.0)
    with rc_context(RC):
        fig = _new_fig(w_in, h_in)
        ax = fig.add_subplot(111)
        x0, x1 = lo - span * 0.55, hi + span * 0.55
        ax.plot([x0, x1], [0, 0], color=TRACK, lw=3, solid_capstyle="round", zorder=1)
        ax.barh(0, hi - lo, left=lo, height=0.36, color=SOFT, edgecolor=ACCENT, linewidth=1.4, zorder=2)
        ax.plot([mid, mid], [-0.26, 0.26], color=ACCENT, lw=3, solid_capstyle="butt", zorder=3)
        ax.scatter([mid], [0], s=60, color=ACCENT, edgecolor="white", linewidth=1.5, zorder=4)
        for x, tag, val_y, ha in ((lo, "P25", -0.42, "center"), (hi, "P75", -0.42, "center")):
            ax.text(x, val_y, format_money(x, cur), ha=ha, va="top", fontsize=9.5, color=INK)
            ax.text(x, val_y - 0.30, tag + (" · market followers" if tag == "P25" else " · market leaders"),
                    ha=ha, va="top", fontsize=8, color=MUTED)
        ax.text(mid, 0.42, format_money(mid, cur), ha="center", va="bottom", fontsize=11.5,
                fontweight="bold", color=INK)
        ax.text(mid, 0.80, "Median · market payers", ha="center", va="bottom", fontsize=8, color=MUTED)
        ax.set_xlim(x0, x1)
        ax.set_ylim(-1.15, 1.15)
        ax.axis("off")
        fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.01)
        return _png(fig)


def seniority_counts(brief: MarketBrief) -> list[tuple[str, float]]:
    ins = _insight(brief, "seniority")
    if ins is None:
        return []
    by_name = {m.name.lower(): _num(m) for m in ins.metrics}
    out = [(s, by_name[s]) for s in (*SENIORITY_ORDER, "unspecified") if by_name.get(s)]
    return [(s, v) for s, v in out if v and v > 0]


def chart_seniority(brief: MarketBrief, w_in: float, h_in: float) -> bytes | None:
    data = seniority_counts(brief)
    if not data:
        return None
    total = sum(v for _, v in data)
    cols = [SENIORITY_RAMP[SENIORITY_ORDER.index(s)] if s in SENIORITY_ORDER else NEUTRAL for s, _ in data]
    with rc_context(RC):
        fig = _new_fig(w_in, h_in)
        size = min(h_in, w_in * 0.5) / h_in            # square donut on the left
        ax = fig.add_axes((0.0, (1 - size) / 2, size * h_in / w_in, size))
        ax.pie([v for _, v in data], colors=cols, startangle=90, counterclock=False,
               wedgeprops={"width": 0.36, "edgecolor": "white", "linewidth": 2})
        ax.text(0, 0.1, format_count(total), ha="center", va="center", fontsize=15, fontweight="bold")
        ax.text(0, -0.2, "postings", ha="center", va="center", fontsize=8.5, color=MUTED)
        ax.set_aspect("equal")
        ax.axis("off")
        # Legend with values: swatch, level, share (identity never by colour alone).
        x0 = size * h_in / w_in + 0.06
        step = min(0.15, 0.86 / len(data))
        y = 0.5 + step * (len(data) - 1) / 2
        for (name, v), c in zip(data, cols, strict=True):
            fig.patches.append(matplotlib.patches.FancyBboxPatch(
                (x0, y - 0.025), 0.035, 0.05, boxstyle="round,pad=0,rounding_size=0.008",
                transform=fig.transFigure, facecolor=c, edgecolor="none"))
            fig.text(x0 + 0.06, y, name.title(), va="center", ha="left", fontsize=9.5, color=INK)
            fig.text(0.99, y, f"{v / total * 100:.0f}%", va="center", ha="right", fontsize=9.5,
                     fontweight="bold", color=INK)
            y -= step
        return _png(fig)


def recency_bars(brief: MarketBrief) -> list[Metric]:
    ins = _insight(brief, "recency")
    if ins is None:
        return []
    return [m for m in ins.metrics if m.unit == "percent" and _num(m) is not None]


def chart_recency(brief: MarketBrief, w_in: float, h_in: float) -> bytes | None:
    bars = recency_bars(brief)
    if not bars:
        return None
    labels = [m.name.replace(" (of those up to 60 days old)", "\n(of postings up to 60 days old)") for m in bars]
    return _hbar(labels, [float(m.value) for m in bars], [format_metric_value(m, None) for m in bars],
                 w_in, h_in, xmax=100.0, track=True, label_width=60)


def skill_metrics(brief: MarketBrief) -> list[Metric]:
    ins = _insight(brief, "skills")
    if ins is None:
        return []
    ms = [m for m in ins.metrics if m.name not in SKILL_SUMMARY and _num(m) is not None]
    if not ms:
        return []
    unit = ms[0].unit
    return [m for m in ms if m.unit == unit][:10]


def chart_skills(brief: MarketBrief, w_in: float, h_in: float) -> bytes | None:
    ms = skill_metrics(brief)
    if not ms:
        return None
    jd = set(brief.recommendations.top_skills_for_jd)
    hl = {i for i, m in enumerate(ms) if m.name in jd} or None
    xmax = 100.0 if ms[0].unit == "percent" else None
    return _hbar([m.name for m in ms], [float(m.value) for m in ms], [format_metric_value(m, None) for m in ms],
                 w_in, h_in, highlight=hl, xmax=xmax if xmax and max(float(m.value) for m in ms) > 60 else None)


def employer_metrics(brief: MarketBrief) -> tuple[list[Metric], list[Metric]]:
    ins = _insight(brief, "employers")
    if ins is None:
        return [], []
    bars = [m for m in ins.metrics if m.name not in EMPLOYER_SUMMARY and m.unit == "postings"
            and _num(m) is not None]
    summary = [m for m in ins.metrics if m.name in EMPLOYER_SUMMARY]
    return bars[:8], summary


def chart_employers(brief: MarketBrief, w_in: float, h_in: float) -> bytes | None:
    bars, _ = employer_metrics(brief)
    if not bars:
        return None
    return _hbar([m.name for m in bars], [float(m.value) for m in bars],
                 [format_metric_value(m, None) for m in bars], w_in, h_in, label_width=34,
                 highlight={i for i, m in enumerate(bars) if float(m.value) == max(float(b.value) for b in bars)})


# ---- layout blocks -----------------------------------------------------------------------------------
class _Rule(Flowable):
    def __init__(self, width: float, colour: str = RULE, thickness: float = 0.8, space: float = 6) -> None:
        super().__init__()
        self.width, self.colour, self.thickness, self.space = width, colour, thickness, space

    def wrap(self, aw: float, ah: float) -> tuple[float, float]:
        self.width = aw  # span the frame, also when KeepInFrame shrinks the page
        return self.width, self.thickness + 2 * self.space

    def draw(self) -> None:
        self.canv.setStrokeColor(colors.HexColor(self.colour))
        self.canv.setLineWidth(self.thickness)
        self.canv.line(0, self.space, self.width, self.space)


def _safe_chart(fn: Callable[[MarketBrief, float, float], bytes | None], brief: MarketBrief,
                w_in: float, h_in: float, missing: str, st: dict[str, ParagraphStyle]) -> Flowable:
    try:
        png = fn(brief, w_in, h_in)
    except Exception as e:  # noqa: BLE001 - one broken chart must never break the report
        log.warning("PDF chart %s failed: %s", fn.__name__, e)
        png = None
        missing = "This chart could not be drawn for this brief."
    if png is None:
        return _panel([_p(missing, st["note"])], w_in * inch, pad=10)
    return _image(png, w_in, h_in)


def _panel(content: list[Any], width: float, *, bg: str = PANEL, pad: float = 9) -> Table:
    t = Table([[content]], colWidths=[width])
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor(bg)),
        ("LEFTPADDING", (0, 0), (-1, -1), pad), ("RIGHTPADDING", (0, 0), (-1, -1), pad),
        ("TOPPADDING", (0, 0), (-1, -1), pad), ("BOTTOMPADDING", (0, 0), (-1, -1), pad),
        ("ROUNDEDCORNERS", [5, 5, 5, 5]),
    ]))
    return t


def _section(title: str, caption: str | None, st: dict[str, ParagraphStyle]) -> list[Any]:
    out: list[Any] = [_p(title, st["h2"])]
    if caption:
        out.append(_pm(caption, st["small"]))
    out.append(Spacer(1, 4))
    return out


def _page_header(eyebrow: str, title: str, brief: MarketBrief, st: dict[str, ParagraphStyle]) -> list[Any]:
    role = brief.request.role or brief.recommendations.suggested_job_title
    return [_p(f"{eyebrow.upper()}  ·  {role}, {_place(brief)}", st["eyebrow"]), Spacer(1, 3),
            _p(title, st["h1"]), _Rule(CONTENT_W, space=5)]


def _two_col(left: list[Any], right: list[Any], gap: float = 14) -> Table:
    w = (CONTENT_W - gap) / 2
    t = Table([[left, "", right]], colWidths=[w, gap, w])
    t.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"),
                           *[(k, (0, 0), (-1, -1), 0) for k in
                             ("LEFTPADDING", "RIGHTPADDING", "TOPPADDING", "BOTTOMPADDING")]]))
    return t


# ---- pages -------------------------------------------------------------------------------------------
def _tiles(brief: MarketBrief, st: dict[str, ParagraphStyle]) -> Table:
    cur = _currency(brief)
    tiles: list[tuple[str, str, str]] = []
    rel = _key(brief, "Relevant postings")
    rel_v = _num(rel)
    tiles.append((format_count(rel_v) if rel_v is not None else format_count(brief.run_notes.postings_analysed),
                  "relevant postings analysed", "RELEVANT POSTINGS"))
    med = _num(_key(brief, "Median pay"))
    if med is not None:
        head, sub = _money_parts(med, cur)
        tiles.append((head, sub, "MEDIAN PAY"))
    else:
        pay = _insight(brief, "compensation")
        tiles.append(("—", f"Not enough pay data (n = {pay.posting_count if pay else 0})", "MEDIAN PAY"))
    disc = _key(brief, "Pay disclosed")
    tiles.append((format_metric_value(disc, cur) if disc else "—",
                  "of relevant postings state pay" if disc else "not reported", "PAY DISCLOSED"))
    fresh = _key(brief, "Posted in the last 7 days")
    tiles.append((format_metric_value(fresh, cur) if fresh else "—",
                  "of dated postings are under a week old" if fresh else "not reported", "POSTED IN LAST 7 DAYS"))
    gap = 8
    w = (CONTENT_W - 3 * gap) / 4
    cells: list[Any] = []
    for value, sub, label in tiles:
        vstyle = st["tile_value"] if len(value) <= 7 else st["tile_value_sm"]
        cells += [[_p(label, st["tile_label"]), Spacer(1, 5), _p(value, vstyle), Spacer(1, 2),
                   _p(sub, st["tile_sub"])], ""]
    t = Table([cells[:-1]], colWidths=[w, gap, w, gap, w, gap, w])
    style: list[Any] = [("VALIGN", (0, 0), (-1, -1), "TOP")]
    for c in (0, 2, 4, 6):
        style += [("BACKGROUND", (c, 0), (c, 0), colors.HexColor(PANEL)),
                  ("LINEABOVE", (c, 0), (c, 0), 2.5, colors.HexColor(ACCENT)),
                  ("LEFTPADDING", (c, 0), (c, 0), 10), ("RIGHTPADDING", (c, 0), (c, 0), 8),
                  ("TOPPADDING", (c, 0), (c, 0), 10), ("BOTTOMPADDING", (c, 0), (c, 0), 12)]
    for c in (1, 3, 5):
        style += [("LEFTPADDING", (c, 0), (c, 0), 0), ("RIGHTPADDING", (c, 0), (c, 0), 0)]
    t.setStyle(TableStyle(style))
    return t


def _caveat_lines(brief: MarketBrief) -> list[str]:
    from scout.render.markdown import _caveats

    return [line.removeprefix("> ⚠️ ").strip() for line in _caveats(brief) if line.strip()]


def page_cover(brief: MarketBrief, st: dict[str, ParagraphStyle]) -> list[Any]:
    scope = brief.search_scope
    role = brief.request.role or brief.recommendations.suggested_job_title
    searched = scope.searched_location or _place(brief)
    story: list[Any] = [
        _p("TALENT MARKET BRIEF", st["eyebrow"]), Spacer(1, 10),
        _p(role, st["title"]), Spacer(1, 2),
        _p(_place(brief), st["place"]), Spacer(1, 8),
        _p(f"Generated {brief.generated_at.strftime('%d %B %Y')}  ·  postings from the last "
           f"{scope.date_window_days} days  ·  searched {searched}", st["meta"]),
    ]
    if scope.widened:
        story.append(_p(f"Search area widened from {scope.requested_location or 'the requested area'} "
                        f"to {searched}.", st["meta"]))
    story += [_Rule(CONTENT_W, space=10)]

    o = brief.hiring_outlook
    colour = OUTLOOK_COLOURS.get(o.label, MID)
    badge_w = 2.35 * inch
    badge = Table([[[_p("HIRING OUTLOOK", st["badge_kicker"]), Spacer(1, 3), _p(o.label, st["badge"])]]],
                  colWidths=[badge_w])
    badge.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), colors.HexColor(colour)),
                               ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                               ("TOPPADDING", (0, 0), (-1, -1), 14), ("BOTTOMPADDING", (0, 0), (-1, -1), 16),
                               ("ROUNDEDCORNERS", [6, 6, 6, 6])]))
    out_ins = next((i for i in brief.insights if i.id == "outlook"), None)
    reason: list[Any] = [_p(o.reason, st["badge_reason"])]
    if out_ins is not None:
        reason += [Spacer(1, 4), _p(f"{out_ins.confidence} confidence · {out_ins.posting_count} postings",
                                    st["small"])]
    row = Table([[badge, reason]], colWidths=[badge_w + 14, CONTENT_W - badge_w - 14])
    row.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("LEFTPADDING", (0, 0), (0, 0), 0),
                             ("LEFTPADDING", (1, 0), (1, 0), 4)]))
    story += [Spacer(1, 4), row, Spacer(1, 18),
              _p("Summary", st["h2"]), Spacer(1, 4), _p(brief.summary, st["lead"]), Spacer(1, 18),
              _tiles(brief, st), Spacer(1, 20)]

    rec = brief.recommendations
    band = rec.recommended_salary_band
    band_text = (f"{format_money(band.p25, band.currency)} – {format_money(band.p75, band.currency)} a year "
                 f"(P25–P75, n = {band.n_used})" if band else (rec.salary_band_note or "not available"))
    skills = ", ".join(rec.top_skills_for_jd) or "none common enough to recommend"
    rows = [("Post as", f"{rec.suggested_job_title} (used in {rec.suggested_job_title_posting_count} postings)"),
            ("Pay band", band_text), ("Lead with", skills)]
    tbl = Table([[_p(k, st["tile_label"]), _p(v, st["body"])] for k, v in rows],
                colWidths=[1.05 * inch, CONTENT_W - 1.05 * inch - 18])
    tbl.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("TOPPADDING", (0, 0), (-1, -1), 3),
                             ("BOTTOMPADDING", (0, 0), (-1, -1), 3), ("LEFTPADDING", (0, 0), (-1, -1), 0)]))
    story += [_panel([_p("At a glance: what to post", st["h3"]), Spacer(1, 6), tbl], CONTENT_W, pad=12)]

    cav = _caveat_lines(brief)
    if cav:
        story += [Spacer(1, 12)] + [_p(f"⚠ {c}", st["small"]) for c in cav]
    story += [Spacer(1, 12), _p(SUPPLY_CAVEAT, st["caveat"])]
    return story


def page_market(brief: MarketBrief, st: dict[str, ParagraphStyle]) -> list[Any]:
    half = (CONTENT_W_IN - 14 / 72) / 2
    f = brief.run_notes.funnel
    funnel_cap = (f"{format_count(f.relevant)} of {format_count(f.retrieved)} retrieved postings were relevant "
                  f"after removing duplicates and screening." if f.retrieved else None)
    sen = seniority_counts(brief)
    sen_cap = "Share of relevant postings by the seniority they ask for." if sen else None
    left = _section("From search results to evidence", funnel_cap, st) + [
        _safe_chart(chart_funnel, brief, half, 2.35, "No funnel counts were recorded for this run.", st)]
    right = _section("Seniority mix", sen_cap, st) + [
        _safe_chart(chart_seniority, brief, half, 2.35, "Seniority was not identified for these postings.", st)]

    band = brief.recommendations.recommended_salary_band
    if band is not None:
        disc = _key(brief, "Pay disclosed")
        sal_cap = (f"{escape(band.currency)} a year, from {band.n_used} usable salaries"
                   + (f" ({format_metric_value(disc, band.currency)} of postings disclose pay)" if disc else "")
                   + ".")
    else:
        sal_cap = None
    note = brief.recommendations.salary_band_note or "There is not enough pay data for a reliable band."
    salary = _section("Advertised pay band", sal_cap, st) + [
        _safe_chart(chart_salary, brief, CONTENT_W_IN, 1.9, note, st)]
    if band is not None:
        salary.append(_p(band.label, st["caveat"]))

    rec_ins = _insight(brief, "recency")
    bits = []
    for name in ("Median age", "Dated postings"):
        m = _metric(rec_ins, name)
        if m is not None:
            bits.append(f"{m.name}: {format_metric_value(m, None)}")
    rec_cap = " · ".join(bits) or None
    nbars = max(len(recency_bars(brief)), 1)
    recency = _section("How fresh the postings are", rec_cap, st) + [
        _safe_chart(chart_recency, brief, CONTENT_W_IN, 0.45 + 0.42 * nbars,
                    "Posting dates were not available for this run.", st)]
    if rec_ins is not None and rec_ins.caveat:
        recency.append(_p(rec_ins.caveat, st["caveat"]))

    return (_page_header("The market", "The market at a glance", brief, st)
            + [Spacer(1, 6), _two_col(left, right), Spacer(1, 16)] + salary + [Spacer(1, 16)] + recency)


def page_post(brief: MarketBrief, st: dict[str, ParagraphStyle]) -> list[Any]:
    rec = brief.recommendations
    ms = skill_metrics(brief)
    sk_ins = _insight(brief, "skills")
    scope = _metric(sk_ins, "Postings with text")
    if ms:
        what = "Share of postings" if ms[0].unit == "percent" else "Postings"
        sk_cap = (f"{what} mentioning each skill"
                  + (f" (of {format_metric_value(scope, None)} postings with text)" if scope else "")
                  + ". Darker bars are the skills recommended for the job description.")
    else:
        sk_cap = None
    skills = _section("Skills employers ask for", sk_cap, st) + [
        _safe_chart(chart_skills, brief, CONTENT_W_IN, 0.35 + 0.27 * max(len(ms), 1),
                    "No skills were common enough to chart.", st)]
    if sk_ins is not None and sk_ins.caveat:
        skills.append(_p(sk_ins.caveat, st["caveat"]))

    bars, summary = employer_metrics(brief)
    emp_cap = " · ".join(f"{m.name}: {format_metric_value(m, None)}" for m in summary) or None
    employers = _section("Who is hiring", emp_cap, st) + [
        _safe_chart(chart_employers, brief, CONTENT_W_IN, 0.35 + 0.27 * max(len(bars), 1),
                    "No direct employer posted often enough to chart.", st)]

    title_block: list[Any] = [_p("RECOMMENDED JOB TITLE", st["tile_label"]), Spacer(1, 4),
                              _p(rec.suggested_job_title, st["big_title"]), Spacer(1, 2),
                              _p(f"Used in {rec.suggested_job_title_posting_count} postings", st["small"])]
    if rec.alternative_titles:
        title_block += [Spacer(1, 8), _p("ALTERNATIVE TITLES", st["tile_label"]), Spacer(1, 3)]
        title_block += [_p(f"{a.title}  ·  {a.posting_count} postings", st["body"]) for a in rec.alternative_titles]
    else:
        title_block += [Spacer(1, 8), _p("No alternative title was common enough to suggest.", st["small"])]

    chips: list[Any] = [_p("SKILLS TO PUT IN THE JOB DESCRIPTION", st["tile_label"]), Spacer(1, 6)]
    if rec.top_skills_for_jd:
        chips += _chip_rows(rec.top_skills_for_jd, CONTENT_W / 2 - 30, st)
    else:
        chips.append(_p("No skill was common enough to recommend.", st["small"]))

    recs = _panel([_two_col(title_block, chips), Spacer(1, 10), _p(rec.rationale, st["body"])],
                  CONTENT_W, pad=12)
    return (_page_header("What to post", "What to post", brief, st)
            + [Spacer(1, 4)] + skills + [Spacer(1, 12)] + employers + [Spacer(1, 12), recs])


def _chip_rows(labels: list[str], width: float, st: dict[str, ParagraphStyle]) -> list[Any]:
    """Skill chips packed greedily into rows; each chip is as wide as its text (never split mid-word)."""
    style = st["chip"]
    pad, gap = 20.0, 5.0
    rows: list[list[tuple[str, float]]] = [[]]
    used = 0.0
    for label in labels:
        w = min(pdfmetrics.stringWidth(label, style.fontName, style.fontSize) + pad, width)
        if rows[-1] and used + gap + w > width:
            rows.append([])
            used = 0.0
        rows[-1].append((label, w))
        used += (gap if used else 0) + w
    out: list[Any] = []
    for row in rows:
        cells: list[Any] = []
        widths: list[float] = []
        for i, (label, w) in enumerate(row):
            if i:
                cells.append("")
                widths.append(gap)
            chip = Table([[_p(label, style)]], colWidths=[w])
            chip.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), colors.HexColor(SOFT)),
                                      ("TOPPADDING", (0, 0), (-1, -1), 4.5),
                                      ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                                      ("LEFTPADDING", (0, 0), (-1, -1), 4), ("RIGHTPADDING", (0, 0), (-1, -1), 4),
                                      ("ROUNDEDCORNERS", [9, 9, 9, 9])]))
            cells.append(chip)
            widths.append(w)
        t = Table([cells], colWidths=widths, hAlign="LEFT")
        t.setStyle(TableStyle([*[(k, (0, 0), (-1, -1), 0) for k in
                                 ("LEFTPADDING", "RIGHTPADDING", "TOPPADDING", "BOTTOMPADDING")]]))
        out += [t, Spacer(1, gap)]
    return out


def _pill(text: str, colour: str, st: dict[str, ParagraphStyle], width: float = 0.95 * inch) -> Table:
    t = Table([[_p(text, st["pill"])]], colWidths=[width])
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), colors.HexColor(colour)),
                           ("TOPPADDING", (0, 0), (-1, -1), 2.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
                           ("LEFTPADDING", (0, 0), (-1, -1), 4), ("RIGHTPADDING", (0, 0), (-1, -1), 4),
                           ("ROUNDEDCORNERS", [6, 6, 6, 6])]))
    return t


def _insight_block(ins: Insight, cur: str | None, st: dict[str, ParagraphStyle]) -> list[Any]:
    title = DIMENSION_TITLES.get(ins.dimension, ins.dimension.title())
    head = Table([[_p(title, st["h3"]), _pill(f"{ins.confidence} confidence",
                                              CONFIDENCE_COLOURS.get(ins.confidence, MID), st, 1.35 * inch),
                   _p(f"{format_count(ins.posting_count)} postings", st["small"])]],
                 colWidths=[1.9 * inch, 1.35 * inch + 10, CONTENT_W - 3.25 * inch - 10])
    head.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("LEFTPADDING", (0, 0), (-1, -1), 0),
                              ("RIGHTPADDING", (0, 0), (-1, -1), 0), ("LEFTPADDING", (2, 0), (2, 0), 4),
                              ("TOPPADDING", (0, 0), (-1, -1), 0), ("BOTTOMPADDING", (0, 0), (-1, -1), 0)]))
    out: list[Any] = [head, Spacer(1, 3), _p(ins.statement, st["body"])]
    if ins.metrics:
        line = "  ·  ".join(f"{escape(m.name)}: <b>{escape(format_metric_value(m, cur))}</b>" for m in ins.metrics)
        out.append(_pm(line, st["small"]))
    elif ins.dimension == "compensation":
        out.append(_p(not_enough(ins.posting_count), st["small"]))
    if ins.caveat:
        out.append(_p(ins.caveat, st["caveat"]))
    out.append(_Rule(CONTENT_W, space=4))
    return out


def page_insights(brief: MarketBrief, st: dict[str, ParagraphStyle]) -> list[Any]:
    cur = _currency(brief)
    story = _page_header("Insights", "Insights and confidence", brief, st)
    for ins in brief.insights:
        try:
            story += _insight_block(ins, cur, st)
        except Exception as e:  # noqa: BLE001
            log.warning("PDF insight %s failed: %s", ins.id, e)
            story.append(_p(f"{ins.id}: could not be laid out.", st["note"]))

    n = brief.run_notes
    f = n.funnel
    lines = [
        (f"<b>Funnel:</b> {format_count(f.retrieved)} retrieved → {format_count(f.unique)} unique "
         f"({format_count(f.duplicates_removed)} duplicates removed, {format_count(f.multi_location_merged)} "
         f"multi-location merged) → {format_count(f.screened)} screened → {format_count(f.relevant)} relevant."),
        (f"<b>Searching:</b> {n.api_calls} source calls ({n.http_requests} HTTP requests), "
         f"{n.broaden_attempts} broadened search(es), {n.date_window_days}-day window."),
    ]
    if n.models_used:
        lines.append(f"<b>Models:</b> {escape(', '.join(n.models_used))}.")
    if n.assumptions_made:
        lines.append("<b>Assumptions:</b> " + escape("; ".join(n.assumptions_made)) + ".")
    if n.currency_note:
        lines.append(f"<b>Currency:</b> {escape(n.currency_note)}")
    issues = [*n.warnings, *n.errors]
    lines.append("<b>Warnings:</b> " + (escape("; ".join(f"{i.code}: {i.message}" for i in issues))
                                        if issues else "none."))
    ds = brief.data_source
    lines.append(f"<b>Data source:</b> {escape(ds.attribution_text)} ({escape(ds.url)}).")
    method = [_p("How this was worked out", st["h3"]), Spacer(1, 4)]
    method += [_pm(line, st["small"]) for line in lines]
    method += [Spacer(1, 5), _p(SUPPLY_CAVEAT, st["caveat"])]
    story += [Spacer(1, 6), _panel(method, CONTENT_W, pad=11)]
    return story


# ---- document ----------------------------------------------------------------------------------------
PAGES: tuple[tuple[str, Callable[[MarketBrief, dict[str, ParagraphStyle]], list[Any]]], ...] = (
    ("cover", page_cover), ("market", page_market), ("post", page_post), ("insights", page_insights),
)


def _footer_painter(brief: MarketBrief) -> Callable[[Any, Any], None]:
    source = brief.data_source.name

    def paint(canvas: Any, doc: Any) -> None:
        canvas.saveState()
        canvas.setFillColor(colors.HexColor(ACCENT))
        canvas.rect(0, PAGE_H - 5, PAGE_W, 5, stroke=0, fill=1)
        canvas.setStrokeColor(colors.HexColor(RULE))
        canvas.setLineWidth(0.6)
        y = MARGIN_BOTTOM - 8 * mm
        canvas.line(MARGIN_X, y + 11, PAGE_W - MARGIN_X, y + 11)
        canvas.setFont(FONT, 7.5)
        canvas.setFillColor(colors.HexColor(MUTED))
        canvas.drawString(MARGIN_X, y, f"Talent Market Scout · data: {source}")
        canvas.drawRightString(PAGE_W - MARGIN_X, y, f"{doc.page} / {len(PAGES)}")
        canvas.restoreState()

    return paint


def render_pdf(brief: MarketBrief, path: Path) -> Path:
    """Write the four-page PDF report for `brief` to `path` and return the path."""
    _register_fonts()
    st = _styles()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    role = brief.request.role or brief.recommendations.suggested_job_title
    doc = SimpleDocTemplate(str(path), pagesize=A4, leftMargin=MARGIN_X, rightMargin=MARGIN_X,
                            topMargin=MARGIN_TOP, bottomMargin=MARGIN_BOTTOM,
                            title=f"Talent market brief: {role}, {_place(brief)}",
                            author="Talent Market Scout", subject=SUPPLY_CAVEAT)
    story: list[Any] = []
    for i, (name, build) in enumerate(PAGES):
        try:
            content = build(brief, st)
        except Exception as e:  # noqa: BLE001 - a broken section becomes a note, never a crash
            log.warning("PDF page %s failed: %s", name, e)
            content = [_p("This page could not be laid out for this brief.", st["note"])]
        # Shrink-to-fit keeps every section on exactly one page (fixed four-page report).
        story.append(KeepInFrame(CONTENT_W, CONTENT_H - 2, content, mode="shrink"))
        if i < len(PAGES) - 1:
            story.append(PageBreak())
    painter = _footer_painter(brief)
    doc.build(story, onFirstPage=painter, onLaterPages=painter)
    return path
