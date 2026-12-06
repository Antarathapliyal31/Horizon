"""
horizon/ui/report.py — "Download my plan (PDF)": one dated report built by code (no LLM).

Contents: the headline numbers, the fan chart, things to watch, the profile tables,
the assumptions and the disclaimer. Everything comes from the same tool outputs the
dashboard shows (logic.baseline), so the PDF and the screen always agree.
Uses reportlab for the pages and matplotlib for the chart image.
"""
from __future__ import annotations

import io
from datetime import date
from typing import Optional
from xml.sax.saxutils import escape

from models.profile import HouseholdProfile

INK = "#14213D"
MUTED = "#4A5568"
TEAL = "#2B7A78"


def _chart_png(mc: dict) -> bytes:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter

    fc = mc["fan_chart"]
    years, p = fc["years"], fc["today_dollars"]
    fig, ax = plt.subplots(figsize=(7.0, 3.0), dpi=160)
    ax.fill_between(years, p["10"], p["90"], color=TEAL, alpha=0.18, linewidth=0,
                    label="10th-90th percentile")
    ax.fill_between(years, p["30"], p["70"], color=TEAL, alpha=0.38, linewidth=0,
                    label="30th-70th percentile")
    ax.plot(years, p["50"], color=INK, linewidth=1.8, label="Typical path")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"${v / 1e6:.1f}M"))
    ax.set_ylabel("Total savings (today's dollars)", fontsize=8, color=MUTED)
    ax.set_xlabel("Year", fontsize=8, color=MUTED)
    ax.tick_params(labelsize=7, colors=MUTED)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(fontsize=7, frameon=False, loc="upper left")
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    plt.close(fig)
    return buf.getvalue()


def build_plan_pdf(profile: HouseholdProfile, base: dict, year: int,
                   today: Optional[date] = None) -> bytes:
    """base = logic.baseline(profile, year): the same numbers as the dashboard."""
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import LETTER
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import inch
    from reportlab.platypus import (Image, Paragraph, SimpleDocTemplate, Spacer, Table,
                                    TableStyle)

    from agent.compose import DISCLAIMER
    from agent.runner import merged_assumptions
    from horizon.ui.logic import net_worth_line, profile_tables

    today = today or date.today()
    ss = getSampleStyleSheet()
    h1 = ParagraphStyle("h1", parent=ss["Title"], fontSize=20, textColor=colors.HexColor(INK),
                        alignment=0, spaceAfter=4)
    h2 = ParagraphStyle("h2", parent=ss["Heading2"], fontSize=13,
                        textColor=colors.HexColor(INK), spaceBefore=12, spaceAfter=6)
    body = ParagraphStyle("body", parent=ss["BodyText"], fontSize=9.5, leading=13,
                          textColor=colors.HexColor(MUTED))
    small = ParagraphStyle("small", parent=body, fontSize=8, leading=10)

    def p(text: str, style=body) -> Paragraph:
        return Paragraph(escape(str(text)), style)

    def table(rows: list[dict]) -> Table:
        head = list(rows[0].keys())
        data = [[p(h, small) for h in head]] + [[p(r[h], small) for h in head] for r in rows]
        t = Table(data, repeatRows=1, hAlign="LEFT",
                  colWidths=[(7.0 * inch) / len(head)] * len(head))
        t.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E3EEF0")),
            ("LINEBELOW", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
        ]))
        return t

    names = " and ".join(m.name for m in profile.members)
    bs, mc = base["balance_sheet"], base.get("monte_carlo")
    story = [p(f"Horizon plan for {names}", h1),
             p(f"Prepared {today:%B %d, %Y}. All numbers are computed by code from your "
               f"saved profile and the assumptions listed at the end.", body),
             Spacer(1, 8)]

    headline = [{"Savings and investments": f"${bs['total_assets']:,.0f}",
                 "Chance your money lasts": (f"{mc['success_rate'] * 100:.1f}%" if mc
                                             else "Set a retirement goal to see this"),
                 "Net worth": f"${bs['net_worth']:,.0f}"}]
    story += [p("Your plan at a glance", h2), table(headline), Spacer(1, 4),
              p(net_worth_line(bs), small)]
    if mc:
        story += [Spacer(1, 6), Image(io.BytesIO(_chart_png(mc)), width=7.0 * inch,
                                      height=3.0 * inch),
                  p("All accounts added together, across 1,000 simulated markets.", small)]

    findings = base["plan_checker"]["findings"]
    story.append(p("Things to watch", h2))
    if findings:
        for f in findings:
            story.append(p(f"{f['severity'].capitalize()}: {f['message']}"))
    else:
        story.append(p("Nothing to flag right now."))

    story.append(p("Your profile", h2))
    for title, rows in profile_tables(profile, year).items():
        story += [p(title, ParagraphStyle("h3", parent=body, fontSize=10.5,
                                          textColor=colors.HexColor(INK), spaceBefore=6)),
                  table(rows)]

    story.append(p("Assumptions", h2))
    for a in merged_assumptions(base):
        story.append(p(f"{a['name']}: {a['value']} ({a['label']})", small))
    story += [Spacer(1, 12), p(DISCLAIMER, small)]

    buf = io.BytesIO()
    SimpleDocTemplate(buf, pagesize=LETTER, title=f"Horizon plan for {names}",
                      leftMargin=0.75 * inch, rightMargin=0.75 * inch,
                      topMargin=0.7 * inch, bottomMargin=0.7 * inch).build(story)
    return buf.getvalue()
