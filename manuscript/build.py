"""Build the anonymised manuscript and the title page (Word) from the text parts and result tables."""
import subprocess
from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn
from docx.shared import Pt, RGBColor, Inches

HERE = Path(__file__).resolve().parent
RES = HERE.parent / "results"
TITLE = ("Do wider price limits accelerate price adjustment? "
         "Evidence from China’s risk-warning stocks")

reg = pd.read_csv(RES / "regressions.csv")


def row(table, outcome, term="st_main_post"):
    s = reg[(reg.table == table) & (reg.outcome == outcome)]
    if term:
        s = s[s.term == term]
    if len(s) != 1:
        s = s.drop_duplicates(["coef", "se"])
    assert len(s) == 1, (table, outcome, len(s))
    return s.iloc[0]


def stars(p):
    return "\\*" * (3 if p < 0.01 else 2 if p < 0.05 else 1 if p < 0.1 else 0)


def num(x, d=3):
    t = f"{x:.{d}f}"
    if float(t) == 0:
        t = t.lstrip("-")
    return t.replace("-", "−")


def pnum(p, d=3):
    return f"<{10 ** -d:.{d}f}" if p < 10 ** -d else num(p, d)


def cell(table, outcome, term="st_main_post", d=3):
    r = row(table, outcome, term)
    return f"{num(r.coef, d)}{stars(r.p)} ({num(r.se, d)})"


def md_table(caption, header, rows, note):
    out = [f"**{caption}**", "", "| " + " | ".join(header) + " |",
           "|" + "|".join([":" + "-" * (4 if len(header) > 6 else 3)] + ["---:"] * (len(header) - 1)) + "|"]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    out += ["", f"*Note:* {note}"]
    return "\n".join(out)


STARS = "Standard errors in parentheses. \\*\\*\\*, \\*\\* and \\* denote p < 0.01, 0.05 and 0.10."


def table1():
    d = pd.read_csv(RES / "descriptives.csv")
    groups = ["MT", "MC", "GT", "GC"]
    header = ["Variable"] + [f"{g} {p}" for g in groups for p in ("pre", "post")]
    rows = []
    for label, o, scale, dec in [("Absolute return (%)", "abs_ret_w", 1, 2), ("Intraday range (%)", "range_w", 1, 2),
                                 ("Realised volatility (%)", "rv_sqrt_w", 1, 2), ("Log turnover", "log_turnover_w", 1, 2),
                                 ("No price range (% of days)", "zero_range", 100, 1),
                                 ("Touches limit (% of days)", "touch_any", 100, 1),
                                 ("Closes at limit (% of days)", "limit_close", 100, 1)]:
        r = [label]
        for g in groups:
            for p in ("pre", "post"):
                v = d[(d.group == g) & (d.period == p) & (d.outcome == o)]["mean"]
                r.append(num(v.iloc[0] * scale, dec))
        rows.append(r)
    for label, col in [("Stock-days", "n_stockdays"), ("Stocks", "n_stocks")]:
        r = [label]
        for g in groups:
            for p in ("pre", "post"):
                v = d[(d.group == g) & (d.period == p) & (d.outcome == "range_w")][col].iloc[0]
                r.append(f"{int(v):,}")
        rows.append(r)
    return md_table("Table 1. Group means before and after 6 July 2026", header, rows,
                    "MT: main-board risk-warning stocks; MC: matched main-board stocks without a warning; "
                    "GT: ChiNext/STAR risk-warning stocks; GC: matched ChiNext/STAR stocks without a warning. "
                    "Pre: 5 January to 3 July 2026; post: 6 July to 24 December 2026. Continuous variables are "
                    "winsorised at the 1st and 99th percentiles.")


Y = pd.read_csv(RES / "rev2_years.csv", low_memory=False)
Y = Y[Y["sample"] == "all"]
BT = pd.read_csv(RES / "rev2_between.csv")
BT = BT[BT["sample"] == "all"]
YEARS = [2021, 2022, 2023, 2024, 2025, 2026]


def single(year, o, variant="full"):
    x = Y[(Y.table == "single-year") & (Y.outcome == o) & (Y.variant == variant) & (Y.year.astype(str) == str(year))]
    assert len(x) == 1, (year, o, variant, len(x))
    return x.iloc[0]


def versus_mean(o, variant="full"):
    x = Y[(Y.table == "pooled contrast") & (Y.outcome == o) & (Y.variant == variant)
          & (Y.contrast == "2026 minus mean(placebo)")]
    assert len(x) == 1, (o, variant, len(x))
    return x.iloc[0]


def between(o, variant="full"):
    x = BT[(BT.outcome == o) & (BT.variant == variant)]
    assert len(x) == 1, (o, variant, len(x))
    return x.iloc[0]


HB = pd.read_csv(RES / "rev3_holm_between.csv")


def holm_between(o, variant="full"):
    """Holm-adjusted p of the historical prediction test, in brackets; blank for outcomes outside the family."""
    x = HB[HB.family.str.startswith("cross-year") & (HB.outcome == o) & (HB.variant == variant)]
    assert len(x) <= 1
    return f"[{pnum(x.p_between_holm.iloc[0])}]" if len(x) else " "


def fmt(r, d=3):
    return f"{num(r.coef, d)}{stars(r.p)} ({num(r.se, d)})"


def table2():
    rows = []
    for label, o in [("Closes at limit", "limit_close"), ("Overnight after large move", "y_on_all_w"),
                     ("C1: all days, threshold", "C1"), ("C1, upward moves", "C1_up"), ("C1, downward moves", "C1_dn"),
                     ("C2: all days, no threshold", "C2"), ("Intraday range", "range_w"), ("Absolute return", "abs_ret_w")]:
        v = [single(y, o) for y in YEARS] + [versus_mean(o)]
        rows.append([label] + [f"{num(x.coef)}{stars(x.p)}" for x in v] + [pnum(between(o).p)])
        rows.append([" "] + [f"({num(x.se)})" for x in v] + [holm_between(o)])
    return md_table("Table 2. Triple-difference estimates in the reform year and five placebo years",
                    ["Outcome"] + [str(y) for y in YEARS] + ["2026 minus placebo mean", "Prediction test p"], rows,
                    "Coefficient on ST × Main × Post in equation (1), estimated for each year. Returns and ranges are in "
                    "percentage points; closes at limit is a proportion of days. The last two columns "
                    "compare 2026 with the placebo mean, using clustered standard errors and the historical prediction test of "
                    "equation (2); Holm-adjusted p-values for the five outcomes tested together are in brackets. " + STARS)


def table3():
    rows = []
    for v, vl in [("without_spring", "Without spring"), ("warned_since_jan", "Warned since January")]:
        for label, o in [("Closes at limit", "limit_close"), ("Overnight after large move", "y_on_all_w"), ("C1", "C1"),
                         ("C1, upward moves", "C1_up"), ("C2", "C2"), ("Intraday range", "range_w")]:
            p = [single(y, o, v).coef for y in YEARS[:-1]]
            bt = between(o, v)
            rows.append([f"{vl}: {label}", fmt(single(2026, o, v)), num(bt.placebo_mean),
                         f"{num(min(p))} to {num(max(p))}", fmt(versus_mean(o, v)), f"{pnum(bt.p)} {holm_between(o, v)}".strip()])
    return md_table("Table 3. Restricted samples",
                    ["Sample and outcome", "2026", "Placebo mean", "Placebo range", "Difference", "Prediction test p"], rows,
                    "Difference: 2026 minus the placebo mean, pooled model. Without spring: 10 April to the last trading day "
                    "before the event removed in every year; Table S9 also drops large moves whose next opening falls in that window. Holm-adjusted p-values for the five outcomes of each sample in brackets, as "
                    "in Table 2; upward C1 is part of C1 and was not in the family fixed beforehand. " + STARS)


def table4():
    d = pd.read_csv(RES / "rev3_decomposition.csv")
    c = d[(d.table == "cells") & (d.component == "MT")].set_index("ordering")
    rows = []
    for label, col, dec in [("Events closing at limit (number)", "n_limit_close", 0), ("Other events (number)", "n_other", 0),
                            ("Overnight, limit closes (%)", "mean_limit_close", 2), ("Overnight, other events (%)", "mean_other", 2),
                            ("Overnight, all events (%)", "mean_all", 2)]:
        rows.append([label] + [f"{int(c.loc[q, col]):,}" if dec == 0 else num(c.loc[q, col], dec) for q in ("pre", "post")] + [" "])
    f = d[(d.table == "decomposition") & (d.outcome == "y_on_all_w")]
    assert set(f.boot_B.dropna()) == {1999}

    def est(method, order, comp):
        x = f[(f.method == method) & (f.ordering == order) & (f.component == comp)]
        assert len(x) == 1, (method, order, comp, len(x))
        x = x.iloc[0]
        return f"{num(x.estimate, 2)} [{num(x.boot_ci_lo, 2)}, {num(x.boot_ci_hi, 2)}]"

    rows.append(["**Triple difference**", "**Composition**", "**Within**", "**Total**"])
    for m, ml in [("FE regression", "Regression"), ("raw means", "Raw means")]:
        for o, ol in [("V1 (pre means)", "pre-reform means"), ("V2 (post means)", "post-reform means"), ("avg(V1,V2)", "average")]:
            rows.append([f"{ml}, {ol}", est(m, o, "composition"), est(m, o, "within"), est(m, "none", "total")])
    return md_table("Table 4. Composition of large-move events and decomposition of the overnight effect",
                    ["Treated stocks", "Before", "After", " "], rows,
                    "Signed overnight returns after all events with a valid next opening price in the same period. The lower "
                    "panel splits the triple difference, in percentage points, with 95% intervals from a stock bootstrap "
                    "(1,999 draws).")


def table_robustness():
    """Table S9: range estimates as before, overnight estimates on all events."""
    q = pd.read_csv(RES / "rev3_robustness.csv")
    q = q[q.outcome.isin(["y_on_all_w", "y_on"]) & ~q.spec.str.startswith("permutation")]
    q = q[q.term.isin(["st_main_post", "treated_post", "main_post"])]

    def ov(start):
        x = q[q.spec.str.startswith(start)]
        assert len(x) == 1, (start, len(x))
        return fmt(x.iloc[0])

    inc = pd.read_csv(RES / "exploratory_incumbent_regressions.csv")
    x = inc[(inc.outcome == "range_w") & inc.table.str.contains("H1") & ~inc.table.str.contains("(?i)placebo")
            & (inc.term == "st_main_post")].drop_duplicates(["coef", "se"])
    assert len(x) == 1
    ex = pd.read_csv(RES / "rev_exchange.csv")
    eb = pd.read_csv(RES / "rev_ebal.csv")
    e = eb[(eb.section == "regression") & (eb.weights == "entropy") & (eb.outcome == "range_w")]

    def exch(sc):
        return fmt(ex[(ex.scope == sc) & (ex.outcome == "range_w")].iloc[0])

    rows = [["Baseline", cell("H1/H5 main", "range_w"), ov("baseline")],
            ["Excluding 10 April–3 July", cell("Val c: drop anticipation", "range_w"), ov("drop anticipation")],
            ["All unmatched controls", cell("Val d: full controls", "range_w"), ov("all unmatched controls")],
            ["Main board only", cell("Val e: MT vs MC", "range_w", None), ov("MT vs MC")],
            ["Against ChiNext/STAR warned only", cell("Val e: MT vs GT", "range_w", None), ov("MT vs GT")],
            ["No status change", cell("Val g: clean window", "range_w"), ov("clean window")],
            ["Not winsorised", cell("Val h: unwinsorised", "range"), ov("not winsorised")],
            ["Warned since January", fmt(x.iloc[0]), ov("warned since January")],
            ["Size and price controls", cell("EXPLORATORY size/price", "range_w"), ov("size and price controls")],
            ["Shanghai only", exch("SH"), ov("Shanghai only")],
            ["Shenzhen only", exch("SZ"), ov("Shenzhen only")],
            ["Entropy balancing", fmt(e.iloc[0]), ov("entropy balancing")]]
    pm = pd.read_csv(RES / "rev3_robustness.csv")
    pm = pm[pm.spec.str.startswith("permutation") & (pm.outcome == "y_on_all_w")]
    assert len(pm) == 3
    perm = "; ".join(f"{n} {num(x.coef, 2)} (p = {num(x.p, 4)})" for n, x in zip(("both exchanges", "Shanghai", "Shenzhen"), pm.itertuples()))
    return md_table("Table S9. Robustness within 2026",
                    ["Specification", "Intraday range", "Overnight after large move"], rows,
                    "Triple-difference estimates under the stated change. The overnight column uses all events with a valid "
                    "next opening price in the same period. Excluding 10 April–3 July drops an event if its day or the next trading day falls in the window (65 fewer observations than in Table 3 of the paper, which uses the event day only, hence −1.489 against −1.476). Permutation of the board label among warned stocks within exchange "
                    f"(9,999 draws), overnight outcome, adjusted mean change of main-board minus growth-board stocks: {perm}. " + STARS)


def figure(n, file, caption, note):
    return f"**Figure {n}. {caption}**\n\n![]({RES / file}){{width=6.0in}}\n\n*Note:* {note}"


def manuscript_md():
    body = "\n\n".join((HERE / f).read_text() for f in ["abstract.md", "part1.md", "part2.md", "part3.md", "references.md"])
    for key, val in {
        "{{TABLE1}}": table1(), "{{TABLE2}}": table2(), "{{TABLE3}}": table3(), "{{TABLE4}}": table4(),
        "{{FIGURE1}}": figure(1, "rev2_fig_years.png", "Triple-difference estimates by year",
                              "Points are estimates with 95% confidence intervals; circles mark the reform year. Shaded areas "
                              "are model-based 95% prediction intervals for a new year, based on the five placebo estimates."),
        "{{FIGURE2}}": figure(2, "rev3_fig_logvr.png", "Effect on the log variance ratio by return horizon",
                              "Effect on log k-day variance less the effect on log one-day variance. The shaded area is the "
                              "joint 95% interval for 2026."),
    }.items():
        assert key in body, key
        body = body.replace(key, val)
    assert "{{" not in body, body[body.index("{{"):][:40]
    return f"---\ntitle: \"{TITLE}\"\n---\n\n" + body


def style(path, double=True):
    doc = Document(path)
    for st in doc.styles:
        if st.type != 1:
            continue
        st.font.name = "Times New Roman"
        rpr = st.element.get_or_add_rPr()
        fonts = rpr.find(qn("w:rFonts"))
        if fonts is not None:
            for a in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
                fonts.set(qn(a), "Times New Roman")
            for a in ("w:asciiTheme", "w:hAnsiTheme", "w:cstheme", "w:eastAsiaTheme"):
                fonts.attrib.pop(qn(a), None)
        st.font.color.rgb = RGBColor(0, 0, 0)
        st.font.size = Pt(16 if st.name == "Title" else 14 if st.name == "Heading 1" else 12)
        if double and st.name in ("Normal", "Body Text", "First Paragraph"):
            st.paragraph_format.line_spacing = 2.0
    for sec in doc.sections:
        sec.page_width, sec.page_height = Inches(8.27), Inches(11.69)
        sec.left_margin = sec.right_margin = sec.top_margin = sec.bottom_margin = Inches(1)
    for t in doc.tables:
        t.style = doc.styles["Table"] if "Table" in [s.name for s in doc.styles] else t.style
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        n = len(t.columns)
        size = 8 if n > 6 else 9 if n > 4 else 10
        if n > 3:
            t.autofit = False
            first = 1.45 if n > 6 else 1.9 if n > 4 else 2.2
            widths = [first] + [(6.27 - first) / (n - 1)] * (n - 1)
            for gc, w in zip(t._tbl.tblGrid.findall(qn("w:gridCol")), widths):
                gc.set(qn("w:w"), str(int(w * 1440)))
            for rr in t.rows:
                for c, w in zip(rr.cells, widths):
                    c.width = Inches(w)
        if n > 6:
            mar = t._tbl.tblPr.makeelement(qn("w:tblCellMar"), {})
            for side in ("left", "right"):
                mar.append(mar.makeelement(qn(f"w:{side}"), {qn("w:w"): "40", qn("w:type"): "dxa"}))
            old = t._tbl.tblPr.find(qn("w:tblCellMar"))
            if old is not None:
                t._tbl.tblPr.remove(old)
            look = t._tbl.tblPr.find(qn("w:tblLook"))
            if look is not None:
                look.addprevious(mar)
            else:
                t._tbl.tblPr.append(mar)
        for i, r in enumerate(t.rows):
            trpr = r._tr.get_or_add_trPr()
            trpr.insert(0, trpr.makeelement(qn("w:cantSplit"), {}))
            for c in r.cells:
                for p in c.paragraphs:
                    p.paragraph_format.line_spacing = 1.0
                    p.paragraph_format.space_after = Pt(0)
                    for run in p.runs:
                        run.font.size = Pt(size)
        borders = t._tbl.tblPr.makeelement(qn("w:tblBorders"), {})
        for edge in ("top", "bottom", "insideH"):
            e = borders.makeelement(qn(f"w:{edge}"), {qn("w:val"): "single", qn("w:sz"): "4", qn("w:color"): "808080"})
            borders.append(e)
        mar = t._tbl.tblPr.find(qn("w:tblCellMar"))
        look = t._tbl.tblPr.find(qn("w:tblLayout"))
        anchor = look if look is not None else mar
        if anchor is not None:
            anchor.addprevious(borders)
        else:
            t._tbl.tblPr.append(borders)
    for p in doc.paragraphs:
        if p.text.startswith(("Table ", "Figure ")) and len(p.text) < 90:
            p.paragraph_format.keep_with_next = True
    for el in doc.element.body.iter():
        if el.tag.endswith(("}docPr", "}cNvPr")):
            el.set("descr", "")
            el.set("name", "Figure")
            el.attrib.pop("title", None)
    cp = doc.core_properties
    cp.author = ""
    cp.last_modified_by = ""
    cp.comments = ""
    doc.save(path)


def build(md, out, double=True):
    subprocess.run(["pandoc", "-f", "markdown", "-o", str(HERE / out)], input=md, text=True, check=True, cwd=HERE)
    style(HERE / out, double)


TITLE_PAGE = f"""---
title: "{TITLE}"
---

**Authors**

Quang-Vinh Dang\\
British University Vietnam, Hung Yen, Vietnam\\
Email: vinh.dq4@buv.edu.vn\\
ORCID: 0000-0002-3877-8024

Son P. Nguyen\\
University of Economics Ho Chi Minh City (UEH), Vietnam\\
Email: sonnp.3393@ueh.edu.vn

Thi-Hong-Hanh Nguyen\\
Banking Academy of Vietnam, Hanoi, Vietnam\\
Email: hanh.nth1@hvnh.edu.vn

**Corresponding author:** Quang-Vinh Dang (vinh.dq4@buv.edu.vn)

**Author contributions:** Quang-Vinh Dang led the study and prepared the manuscript. Son P. Nguyen and Thi-Hong-Hanh Nguyen reviewed the literature. All authors reviewed and approved the final manuscript.

**Paper type:** Research paper
"""

if __name__ == "__main__":
    md = manuscript_md()
    build(md, "manuscript_anonymised.docx")
    build(TITLE_PAGE, "title_page.docx", double=False)
    body = md.split("---", 2)[2]
    words = len([w for w in body.replace("|", " ").split() if any(c.isalnum() for c in w)])
    text_only = "\n".join(l for l in body.splitlines() if not l.startswith("|"))
    tw = len([w for w in text_only.split() if any(c.isalnum() for c in w)])
    print(f"words all={words}, excluding table cells={tw}, with 280 x 6 allowance={tw + 1680}")
