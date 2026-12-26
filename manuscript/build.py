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


def fmt(r, d=3):
    return f"{num(r.coef, d)}{stars(r.p)} ({num(r.se, d)})"


def table2():
    rows = []
    for label, o in [("Closes at limit", "limit_close"), ("Overnight after large move", "y_on_all_w"),
                     ("C1: all days, threshold", "C1"), ("C1, upward moves", "C1_up"), ("C1, downward moves", "C1_dn"),
                     ("C2: all days, no threshold", "C2"), ("Intraday range", "range_w"), ("Absolute return", "abs_ret_w")]:
        v = [single(y, o) for y in YEARS] + [versus_mean(o)]
        rows.append([label] + [f"{num(x.coef)}{stars(x.p)}" for x in v] + [num(between(o).p)])
        rows.append([" "] + [f"({num(x.se)})" for x in v] + [" "])
    return md_table("Table 2. Triple-difference estimates in the reform year and five placebo years",
                    ["Outcome"] + [str(y) for y in YEARS] + ["2026 minus placebo mean", "Between-year p"], rows,
                    "Coefficient on ST × Main × Post in equation (1), estimated for each year. Returns and ranges are in "
                    "percentage points; closes at limit is a proportion of days. The last two columns "
                    "test 2026 against the placebo mean, with clustered standard errors and with the between-year t-test "
                    "(4 degrees of freedom). " + STARS)


def table3():
    rows = []
    for v, vl in [("without_spring", "Without spring"), ("warned_since_jan", "Warned since January")]:
        for label, o in [("Closes at limit", "limit_close"), ("Overnight after large move", "y_on_all_w"), ("C1", "C1"),
                         ("C1, upward moves", "C1_up"), ("C2", "C2")]:
            p = [single(y, o, v).coef for y in YEARS[:-1]]
            bt = between(o, v)
            rows.append([f"{vl}: {label}", fmt(single(2026, o, v)), num(bt.placebo_mean),
                         f"{num(min(p))} to {num(max(p))}", fmt(versus_mean(o, v)), num(bt.p)])
    return md_table("Table 3. Restricted samples",
                    ["Sample and outcome", "2026", "Placebo mean", "Placebo range", "Difference", "Between-year p"], rows,
                    "Difference: 2026 minus the placebo mean, pooled model. Without spring: 10 April to the last trading day "
                    "before the event removed in every year. " + STARS)


def table4():
    d = pd.read_csv(RES / "rev_decomposition.csv")
    c = d[(d.outcome == "y_on_w") & (d.table == "A2 cell") & (d.group == "MT")].set_index("period")
    rows = []
    for label, col, k, dec in [("Events closing at limit (number)", "n_L", 1, 0), ("Other events (number)", "n_N", 1, 0),
                               ("Overnight, limit closes (%)", "mean_L", 1, 2), ("Overnight, other events (%)", "mean_N", 1, 2),
                               ("Overnight, all events (%)", "mean_all", 1, 2)]:
        rows.append([label, num(c.loc["pre", col] * k, dec), num(c.loc["post", col] * k, dec), " "])
    f = pd.read_csv(RES / "rev2_decomposition_fe.csv")
    f = f[(f.table == "decomposition") & f["sample"].str.startswith("decomp_S")]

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
                    "Signed overnight returns, events with complete five-day windows and no ex-date. The lower panel splits the "
                    "triple difference, in percentage points, with 95% intervals from a stock bootstrap (499 draws).")


def table_robustness():
    checks = [("Baseline", "H1/H5 main", "H3"),
              ("Excluding 10 April–3 July", "Val c: drop anticipation", "H3 val a: drop anticipation"),
              ("All unmatched controls", "Val d: full controls", "H3 val b: full controls"),
              ("Main board only", "Val e: MT vs MC", "H3 val c: MT vs MC"),
              ("Against ChiNext/STAR warned only", "Val e: MT vs GT", "H3 val d: MT vs GT"),
              ("No status change", "Val g: clean window", "H3 val f: clean window"),
              ("Not winsorised", "Val h: unwinsorised", "H3 check: unwinsorised")]
    rows = []
    for label, t, t3 in checks:
        raw = t == "Val h: unwinsorised"
        term = None if t.startswith("Val e") else "st_main_post"
        o = "y_on" if "unwinsorised" in t3 else "y_on_w"
        rows.append([label, cell(t, "range" if raw else "range_w", term),
                     cell(t3, o, None if " MT vs " in t3 else "st_main_post")])
    inc = pd.read_csv(RES / "exploratory_incumbent_regressions.csv")
    iv = []
    for out in ["range_w", "y_on_w"]:
        x = inc[(inc.outcome == out) & inc.table.str.contains("H1" if out == "range_w" else "H3")
                & ~inc.table.str.contains("(?i)placebo") & (inc.term == "st_main_post")].drop_duplicates(["coef", "se"])
        assert len(x) == 1, (out, x.table.tolist())
        iv.append(fmt(x.iloc[0]))
    rows.append(["Warned since January"] + iv)
    ex = pd.read_csv(RES / "rev_exchange.csv")
    co = pd.read_csv(RES / "rev_controls.csv")
    eb = pd.read_csv(RES / "rev_ebal.csv")

    def one(x):
        assert len(x) >= 1
        return fmt(x.iloc[0])

    rows.append(["Size and price controls", cell("EXPLORATORY size/price", "range_w"),
                 one(co[(co.outcome == "y_on_w") & co.coef.round(3).eq(-1.367)])])
    for sc, label in [("SH", "Shanghai only"), ("SZ", "Shenzhen only")]:
        rows.append([label, one(ex[(ex.scope == sc) & (ex.outcome == "range_w")]),
                     one(ex[(ex.scope == sc) & (ex.outcome == "y_on_w")])])
    e = eb[(eb.section == "regression") & (eb.weights == "entropy")]
    rows.append(["Entropy balancing", one(e[e.outcome == "range_w"]), one(e[e.outcome == "y_on_w"])])
    return md_table("Table S9. Robustness within 2026",
                    ["Specification", "Intraday range", "Overnight after large move"], rows,
                    "Triple-difference estimates under the stated change. The overnight column uses events with complete five-day windows, as in the design note. " + STARS)


def figure(n, file, caption, note):
    return f"**Figure {n}. {caption}**\n\n![]({RES / file}){{width=6.0in}}\n\n*Note:* {note}"


def manuscript_md():
    body = "\n\n".join((HERE / f).read_text() for f in ["abstract.md", "part1.md", "part2.md", "part3.md", "references.md"])
    for key, val in {
        "{{TABLE1}}": table1(), "{{TABLE2}}": table2(), "{{TABLE3}}": table3(), "{{TABLE4}}": table4(),
        "{{FIGURE1}}": figure(1, "rev2_fig_years.png", "Triple-difference estimates by year",
                              "Points are estimates with 95% confidence intervals; circles mark the reform year. Shaded areas "
                              "are 95% prediction intervals for a new year, based on the five placebo estimates."),
        "{{FIGURE2}}": figure(2, "rev2_fig_logvr.png", "Effect on the log variance ratio by return horizon",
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

**Author**

Quang-Vinh Dang

British University Vietnam, Hung Yen, Vietnam

Email: vinh.dq4@buv.edu.vn

ORCID: 0000-0002-3877-8024

**Corresponding author:** Quang-Vinh Dang (vinh.dq4@buv.edu.vn)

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
