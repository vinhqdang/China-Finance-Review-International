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
TITLE = ("Does a wider price limit move price adjustment into the trading day? "
         "Evidence from China’s 2026 reform of risk-warning stocks")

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
                    "Pre: 5 January to 3 July 2026; post: 6 July to 24 December 2026.")


def table2():
    rows = []
    for label, o in [("Absolute return", "abs_ret_w"), ("Intraday range", "range_w"), ("Realised volatility", "rv_sqrt_w"),
                     ("Log turnover", "log_turnover_w"), ("Log Amihud ratio", "ln_amihud_w"), ("No price range", "zero_range"),
                     ("Touches limit", "touch_any"), ("Closes at limit", "limit_close")]:
        main = row("H1/H5 main", o)
        if o in ("abs_ret_w", "range_w"):
            pl = cell("Placebo 2025 H1", o)
        elif o == "rv_sqrt_w":
            pl = "n.a."
        elif o in ("touch_any", "limit_close"):
            pl = cell("Placebo 2025 H5 (supplementary)", o)
        else:
            pl = cell("Placebo 2025 H5", o)
        rows.append([label, cell("H1/H5 main", o), ("< 0.001" if main.p < 0.001 else num(main.p)), f"{int(main.N):,}", pl])
    return md_table("Table 2. Triple-difference estimates: volatility and trading activity",
                    ["Outcome", "Reform 2026", "p", "N", "Placebo 2025"], rows,
                    "Coefficient on ST × Main × Post in equation (1), with stock, board-by-date and status-by-date fixed "
                    "effects; standard errors clustered by stock and date. The placebo year keeps the true 5% limit. "
                    "Realised volatility is unavailable for 2025. " + STARS)


def table3():
    y = pd.read_csv(RES / "exploratory_year_difference.csv")
    y = y[(y["sample"] == "main") & (y.block == "H2")].set_index("outcome")
    rows = []
    for k in [1, 2, 3, 5, 10, 20]:
        o = f"lnvar_k{k}"
        v = y.loc[o]
        rows.append([str(k), cell("H2 main", o), cell("Placebo 2025 H2", o),
                     f"{num(v.diff_2026_minus_2025)} [{num(v['ci_lo_2.5'])}, {num(v['ci_hi_97.5'])}]"])
    return md_table("Table 3. Effect on the log variance of k-day returns",
                    ["k (days)", "Reform 2026", "Placebo 2025", "2026 minus 2025 [95% CI]"], rows,
                    "Triple difference on stock-by-period log variance of overlapping returns; standard errors "
                    "clustered by stock. The last column is exploratory and uses 2,000 stock bootstrap draws. " + STARS)


def table4():
    rows = []
    for label, o in [("Signed overnight return", "y_on_w"), ("Signed next-day return", "y_nd_w"),
                     ("Signed return, days 1–5", "y_cum_w")]:
        rows.append([label, cell("H3", o), f"{int(row('H3', o).N):,}", cell("Placebo 2025 H3", o)])
    rows.append(["Reaches old-limit level (preferred)", cell("H4", "reach"), f"{int(row('H4', 'reach').N):,}", "n.a."])
    for label, t in [("– design-note definition", "H4 variant a"), ("– rounding adjustment only", "H4 variant b"),
                     ("– exclusion only", "H4 variant c")]:
        rows.append([label, cell(t, "reach"), f"{int(row(t, 'reach').N):,}", "n.a."])
    return md_table("Table 4. Continuation after large moves and the magnet effect",
                    ["Outcome", "Reform 2026", "N", "Placebo 2025"], rows,
                    "Coefficient on ST × Main × Post. Continuation is the return multiplied by the sign of the event-day "
                    "return, in percentage points. The magnet outcome is a linear probability; 30-minute data do not "
                    "cover 2025. Standard errors clustered by stock and date. " + STARS)


def table5():
    checks = [("Baseline", "H1/H5 main", "H3"),
              ("Excluding 10 April–3 July", "Val c: drop anticipation", "H3 val a: drop anticipation"),
              ("All unmatched controls", "Val d: full controls", "H3 val b: full controls"),
              ("Main board only (MT v. MC)", "Val e: MT vs MC", "H3 val c: MT vs MC"),
              ("Warned stocks only (MT v. GT)", "Val e: MT vs GT", "H3 val d: MT vs GT"),
              ("No status change in 2026", "Val g: clean window", "H3 val f: clean window"),
              ("Not winsorised", "Val h: unwinsorised", "H3 check: unwinsorised"),
              ("Size and price controls", "EXPLORATORY size/price", None)]
    rows = []
    for label, t, t3 in checks:
        raw = t == "Val h: unwinsorised"
        term = None if t.startswith("Val e") else "st_main_post"
        r = [label, cell(t, "abs_ret" if raw else "abs_ret_w", term), cell(t, "range" if raw else "range_w", term)]
        if t3:
            o = "y_on" if "unwinsorised" in t3 else "y_on_w"
            r.append(cell(t3, o, None if " MT vs " in t3 else "st_main_post"))
        else:
            r.append("n.a.")
        rows.append(r)
    inc = pd.read_csv(RES / "exploratory_incumbent_regressions.csv")

    def icell(tables, o):
        x = inc[(inc.outcome == o) & inc.table.str.contains(tables, regex=True) & ~inc.table.str.contains("(?i)placebo")
                & (inc.term == "st_main_post")].drop_duplicates(["coef", "se"])
        assert len(x) == 1, (o, x.table.tolist())
        x = x.iloc[0]
        return f"{num(x.coef)}{stars(x.p)} ({num(x.se)})"

    rows.append(["Warned since January (exploratory)", icell("H1", "abs_ret_w"), icell("H1", "range_w"), icell("H3", "y_on_w")])
    perm = pd.read_csv(RES / "permutation.csv").set_index("label")
    perm3 = pd.read_csv(RES / "h3_permutation.csv").set_index("label")
    rows.append(["Permutation p-value", num(perm.loc["abs_ret_w"].p_two_sided), num(perm.loc["range_w"].p_two_sided),
                 "< 0.001" if perm3.loc["y_on_w"].p_two_sided < 0.001 else num(perm3.loc["y_on_w"].p_two_sided)])
    return md_table("Table 5. Robustness checks",
                    ["Specification", "Absolute return", "Intraday range", "Overnight continuation"], rows,
                    "Each cell is the effect of the reform under the stated change. The two double differences use "
                    "stock and date fixed effects. " + STARS)


def figure(n, file, caption, note):
    return f"**Figure {n}. {caption}**\n\n![]({RES / file}){{width=6.0in}}\n\n*Note:* {note}"


def manuscript_md():
    body = "\n\n".join((HERE / f).read_text() for f in ["abstract.md", "part1.md", "part2.md", "part3.md", "references.md"])
    for key, val in {
        "{{TABLE1}}": table1(), "{{TABLE2}}": table2(), "{{TABLE3}}": table3(), "{{TABLE4}}": table4(), "{{TABLE5}}": table5(),
        "{{FIGURE1}}": figure(1, "fig1_event_study.png", "Weekly effect on the intraday range",
                              "Coefficients on ST × Main × week from equation (1) with 95% confidence intervals; the "
                              "week of 29 June 2026 is the reference."),
        "{{FIGURE2}}": figure(2, "fig2_variance_horizon.png", "Effect on log return variance by horizon",
                              "Triple-difference estimates with 95% confidence intervals for the reform year and the "
                              "placebo year."),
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
    print(f"words all={words}, excluding table cells={tw}, with 280 x 7 allowance={tw + 1960}")
