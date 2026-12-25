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
TITLE = ("Wider price limits or the calendar? "
         "Placebo-year evidence from China’s 2026 reform of risk-warning stocks")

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


yr = pd.read_csv(RES / "rev_years.csv", dtype={"year": str})
yr["outcome"] = yr.outcome.replace({"C1": "c1", "C2": "c2", "C1_up": "c1_up", "C1_dn": "c1_dn"})


def pick(year, o, variant="all"):
    x = yr[(yr.table == "single-year") & (yr.outcome == o) & (yr.variant == variant) & (yr.year == str(year))]
    assert len(x) == 1, (year, o, variant, len(x))
    return x.iloc[0]


def contrast(kind, o, variant="all"):
    x = yr[(yr.table == "pooled contrast") & (yr.outcome == o) & (yr.variant == variant)]
    key = {"25": "2025", "24": "2024", "avg": "mean"}[kind]
    spec = x.spec.str.lower() + " | " + x["term"].str.lower()
    if kind == "avg":
        x = x[spec.str.contains("mean|avg|average")]
    else:
        x = x[spec.str.contains(key) & ~spec.str.contains("mean|avg|average")]
    assert len(x) == 1, (kind, o, variant, len(x), yr[yr.table == "pooled contrast"][["spec", "term"]].head().values)
    return x.iloc[0]


def fmt(r, d=3):
    return f"{num(r.coef, d)}{stars(r.p)} ({num(r.se, d)})"


def table2():
    rows = []
    for label, o in [("Absolute return", "abs_ret_w"), ("Intraday range", "range_w"), ("Closes at limit", "limit_close")]:
        rows.append([label, fmt(pick(2026, o)), fmt(pick(2025, o)), fmt(pick(2024, o)), fmt(contrast("avg", o))])
    for label, o in [("Realised volatility", "rv_sqrt_w"), ("Log turnover", "log_turnover_w"),
                     ("Log Amihud ratio", "ln_amihud_w"), ("No price range", "zero_range"), ("Touches limit", "touch_any")]:
        if o == "rv_sqrt_w":
            pl = "n.a."
        elif o == "touch_any":
            pl = cell("Placebo 2025 H5 (supplementary)", o)
        else:
            pl = cell("Placebo 2025 H5", o)
        rows.append([label, cell("H1/H5 main", o), pl, "n.a.", "n.a."])
    return md_table("Table 2. Volatility and trading: reform and placebo years",
                    ["Outcome", "Reform 2026", "Placebo 2025", "Placebo 2024", "2026 minus placebo mean"], rows,
                    "Coefficient on ST × Main × Post in equation (1), with stock, board-by-date and status-by-date fixed "
                    "effects; standard errors clustered by stock and date. Placebo years keep the true 5% limit. " + STARS)


MEASURES = [("Overnight return after large move", "y_on_w"), ("C1: all days, threshold", "c1"),
            ("C2: all days, no threshold", "c2")]


def table3():
    rows = []
    for label, o in MEASURES + [("C1, upward moves", "c1_up"), ("C1, downward moves", "c1_dn")]:
        rows.append([label, fmt(pick(2026, o)), fmt(pick(2025, o)), fmt(pick(2024, o)), fmt(contrast("avg", o))])
    return md_table("Table 3. Overnight carry-over (percentage points)",
                    ["Measure", "Reform 2026", "Placebo 2025", "Placebo 2024", "2026 minus placebo mean"], rows,
                    "Signed close-to-open returns; definitions in the method section. The last column pools the three "
                    "years with stock-by-year fixed effects. Standard errors clustered by stock and date. " + STARS)


def table4():
    rows = []
    for v, vl in [("all", "Full sample"), ("excl_apr10", "Without spring"), ("warned", "Warned since January")]:
        for label, o in [("Overnight after large move", "y_on_w"), ("C1", "c1"), ("C2", "c2"), ("Closes at limit", "limit_close")]:
            rows.append([f"{vl}: {label}", fmt(contrast("25", o, v)), fmt(contrast("24", o, v)), fmt(contrast("avg", o, v))])
    return md_table("Table 4. Differences between the reform year and placebo years",
                    ["Sample and outcome", "2026 minus 2025", "2026 minus 2024", "2026 minus mean"], rows,
                    "Differences in triple-difference coefficients. Without spring: 10 April to the event date removed "
                    "from every year. The restricted samples were examined after the 2024 placebo was seen. " + STARS)


def table5():
    d = pd.read_csv(RES / "rev_decomposition.csv")
    d = d[(d.outcome == "y_on_w")]
    c = d[(d.table == "A2 cell") & (d.group == "MT")].set_index("period")
    rows = []
    for label, col, k, dec in [("Events closing at limit (number)", "n_L", 1, 0), ("Other events (number)", "n_N", 1, 0),
                               ("Share closing at limit (%)", "p_L", 100, 1), ("Overnight, limit closes (%)", "mean_L", 1, 2),
                               ("Overnight, other events (%)", "mean_N", 1, 2), ("Overnight, all events (%)", "mean_all", 1, 2)]:
        rows.append([label, num(c.loc["pre", col] * k, dec), num(c.loc["post", col] * k, dec)])
    top = md_table("Table 5. Composition of large-move events",
                   ["Treated stocks", "Before", "After"], rows,
                   "Signed overnight returns of main-board risk-warning stocks; events followed or marked by an ex-date are excluded, so counts differ slightly from those in the text.")
    e = d[d.component.notna() & d["ci_lo_2.5"].notna()]
    return top + "\n\n" + decomposition_text(e)


def decomposition_text(e):
    out = []
    for ver, label in [("V2", "lead ordering"), ("V1", "reverse ordering")]:
        parts = []
        for comp in ["composition", "within"]:
            x = e[e.component.str.contains(comp) & (e.component.str.startswith(ver) | (e.version == ver))]
            assert len(x) == 1, (ver, comp, e[["component", "version", "table"]].values)
            x = x.iloc[0]
            parts.append(f"{comp} {num(x.estimate, 2)} [{num(x['ci_lo_2.5'], 2)}, {num(x['ci_hi_97.5'], 2)}]")
        out.append(f"{label}: " + ", ".join(parts))
    return ("*Triple-difference decomposition (percentage points, stock bootstrap 95% intervals):* "
            + "; ".join(out) + ".")


def table6():
    pl = pd.read_csv(RES / "rev_placebo2024_regressions.csv")
    vp = pd.read_csv(RES / "rev_variance_parts.csv")
    rows = []
    for k in [1, 2, 3, 5, 10, 20]:
        o = f"lnvar_k{k}"
        x = pl[(pl.table == "Placebo 2024 H2") & (pl.k == k)]
        assert len(x) == 1, (k, len(x))
        rows.append([f"Log variance, {k}-day returns", cell("H2 main", o), cell("Placebo 2025 H2", o), fmt(x.iloc[0])])
    for label, o in [("Log overnight variance", "ln_v_on"), ("Log intraday variance", "ln_v_id"), ("Overnight share", "c3")]:
        a = vp[(vp.table == "A4 variance share") & (vp.outcome == o)]
        b = vp[(vp.table == "A4 variance share (2025 placebo)") & (vp.outcome == o)]
        x = pl[(pl.table == "Placebo 2024 A4") & (pl.outcome.str.lower() == o)]
        assert len(a) == len(b) == len(x) == 1, (o, len(a), len(b), len(x), pl[pl.table == "Placebo 2024 A4"].outcome.tolist())
        rows.append([label, fmt(a.iloc[0]), fmt(b.iloc[0]), fmt(x.iloc[0])])
    return md_table("Table 6. Return variance by horizon and time of day",
                    ["Outcome", "Reform 2026", "Placebo 2025", "Placebo 2024"], rows,
                    "Triple difference on stock-by-period variance measures; standard errors clustered by stock. " + STARS)


def table7():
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
    return md_table("Table 7. Robustness within 2026",
                    ["Specification", "Intraday range", "Overnight after large move"], rows,
                    "Effect of the reform under the stated change. " + STARS)


def figure(n, file, caption, note):
    return f"**Figure {n}. {caption}**\n\n![]({RES / file}){{width=6.0in}}\n\n*Note:* {note}"


def manuscript_md():
    body = "\n\n".join((HERE / f).read_text() for f in ["abstract.md", "part1.md", "part2.md", "part3.md", "references.md"])
    for key, val in {
        "{{TABLE1}}": table1(), "{{TABLE2}}": table2(), "{{TABLE3}}": table3(), "{{TABLE4}}": table4(),
        "{{TABLE5}}": table5(), "{{TABLE6}}": table6(), "{{TABLE7}}": table7(),
        "{{FIGURE1}}": figure(1, "fig3_years_monthly.png", "Overnight carry-over by month in the reform and placebo years",
                              "Triple-difference coefficients relative to June of each year, with 95% confidence "
                              "intervals."),
    }.items():
        assert key in body, key
        body = body.replace(key, val)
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
        size = 8 if len(t.columns) > 6 else 10
        if len(t.columns) > 6:
            t.autofit = False
            widths = [1.5] + [(6.27 - 1.5) / (len(t.columns) - 1)] * (len(t.columns) - 1)
            for gc, w in zip(t._tbl.tblGrid.findall(qn("w:gridCol")), widths):
                gc.set(qn("w:w"), str(int(w * 1440)))
            for rr in t.rows:
                for c, w in zip(rr.cells, widths):
                    c.width = Inches(w)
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
        t._tbl.tblPr.append(borders)
    for p in doc.paragraphs:
        if p.text.startswith(("Table ", "Figure ")) and len(p.text) < 90:
            p.paragraph_format.keep_with_next = True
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
    print(f"words all={words}, excluding table cells={tw}, with 280 x 8 allowance={tw + 2240}")
