"""Tables and in-text numbers for the "Final test on 2024" section of the results report.

    python scripts/make_final2024_tables.py      # writes report/tables/tab_final2024.tex, tab_final2024_mx.tex
                                                 #        and report/numbers_2024.tex

Inputs (all committed; nothing is typed by hand):

* results/final2024/tables/*.csv         Brazil 2024 fold (train 2010-2023), written by scripts/final2024_report.py
* results/final2024_mx/tables/*.csv      Mexico 2024 fold (train 2017-2023), same script with DENGUE_COUNTRY=MX
* docs/FINAL_TEST_2024.md, docs/FINAL_TEST_2024_MX.md   the protocols committed before each run: claim wording,
                                         the rules, the date, and Mexico's design-C values

This script is separate from make_results_report.py on purpose: that script never reads 2024 (it asserts
year <= 2023), and the 2024 numbers stay in their own file, numbers_2024.tex.

Signs are written in words in every number used in the text ("19.0 % less error"). Each number that the text
puts next to a fixed word (less/more, confirmed/not confirmed, includes zero) is checked here, so the script
fails rather than writing a sentence that the results no longer support.
"""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "report"
TAB = OUT / "tables"
SRC = {"br": ROOT / "results" / "final2024", "mx": ROOT / "results" / "final2024_mx"}
DOC = {"br": ROOT / "docs" / "FINAL_TEST_2024.md", "mx": ROOT / "docs" / "FINAL_TEST_2024_MX.md"}

NUM: dict[str, str] = {}


def num(key: str, value: str):
    assert key.isalpha() and key not in NUM, key
    NUM[key] = value


# ---------------------------------------------------------------- reading
def protocol(country: str) -> dict:
    """Claim table, date and other facts from a protocol file."""
    text = DOC[country].read_text(encoding="utf-8")
    date = re.search(r"Written and committed on (\d+ \w+ \d{4}), before", text)
    assert date, f"{DOC[country].name}: commit date not found"
    claims = {}
    for line in text.splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) >= 4 and re.fullmatch(r"[HC]\d", cells[0]):
            a, b = [s.strip() for s in cells[2].split("−")]
            claim = cells[1]
            if claim.startswith("Pre-registered: "):
                claim = claim[len("Pre-registered: "):].capitalize() + " (pre-registered)"
            claims[cells[0]] = dict(claim=claim, a=a, b=b,
                                    design_c=cells[3] if country == "mx" else None)
    assert claims, f"{DOC[country].name}: claim table not found"
    return dict(date=date.group(1), claims=claims, text=text)


def results(country: str):
    t = SRC[country] / "tables"
    claims = pd.read_csv(t / "claims.csv").set_index("id")
    extra = pd.read_csv(t / "contrasts_extra.csv")
    means = pd.read_csv(t / "model_means.csv").set_index("model")
    # the claim file must hold exactly the contrasts fixed in the protocol, and agree with the model means
    p = protocol(country)
    assert list(claims.index) == list(p["claims"]), (country, list(claims.index))
    for cid, c in p["claims"].items():
        assert (claims.loc[cid, "a"], claims.loc[cid, "b"]) == (c["a"], c["b"]), (country, cid)
    for _, r in pd.concat([claims, extra]).iterrows():
        assert abs(r.jsd_a - means.loc[r.a, "jsd"]) < 1e-9 and abs(r.jsd_b - means.loc[r.b, "jsd"]) < 1e-9
    return claims, extra, means, p


def contrast(claims, extra, a, b) -> pd.Series:
    rows = pd.concat([claims.reset_index(), extra], ignore_index=True)
    r = rows[(rows.a == a) & (rows.b == b)]
    assert len(r) == 1, (a, b)
    return r.iloc[0]


# ---------------------------------------------------------------- formatting
def signed(x: float) -> str:
    return f"{x:+.1f}"


def ci(lo: float, hi: float) -> str:
    return f"[{lo:+.1f}, {hi:+.1f}]"


def mag(x: float, sign: str) -> str:
    """Size of a change whose direction the text writes in words; fails if the direction is the other one."""
    assert (x < 0) if sign == "less" else (x > 0), f"expected {sign} error, got {x:+.2f}"
    return f"{abs(x):.1f}"


def ci_words(lo: float, hi: float) -> str:
    """A 95 % interval of a relative change in words, e.g. '14.2 to 23.9\\,\\% less error'."""
    if hi < 0:
        return f"{abs(hi):.1f} to {abs(lo):.1f}\\,\\% less error"
    if lo > 0:
        return f"{lo:.1f} to {hi:.1f}\\,\\% more error"
    return f"{abs(lo):.1f}\\,\\% less to {hi:.1f}\\,\\% more error"


def design_c_value(cell: str):
    """'−3.1 %' -> -3.1; a dash (no design-C value) -> None."""
    cell = cell.replace("−", "-").replace("%", "").strip()
    return None if cell in ("–", "-", "") else float(cell)


def esc(s: str) -> str:
    return s.replace("_", r"\_").replace("%", r"\%").replace("−", "--").replace("–", "--")


def result_word(v: str) -> str:
    return {"CONFIRMED": "confirmed", "NOT CONFIRMED": "not confirmed"}.get(v, v.replace("(negative)", "").strip())


def write_table(name, header, rows, align, caption, label, note=""):
    lines = [r"\begin{table}[!htb]", r"\centering", r"\small", f"\\caption{{{caption}}}", f"\\label{{{label}}}",
             r"\resizebox{\linewidth}{!}{%", f"\\begin{{tabular}}{{{align}}}", r"\toprule",
             " & ".join(header) + r" \\", r"\midrule"]
    lines += [r"\midrule" if r == ["--"] else " & ".join(r) + r" \\" for r in rows]
    lines += [r"\bottomrule", r"\end{tabular}}"]
    if note:
        lines.append(f"\\par\\vspace{{2pt}}\\footnotesize {note}")
    lines.append(r"\end{table}")
    (TAB / f"{name}.tex").write_text("\n".join(lines) + "\n")


def table_rows(claims, extra, p, descriptive, mx=False):
    rows = []
    for cid, r in claims.iterrows():
        row = [cid, esc(p["claims"][cid]["claim"]), esc(f"{r.a} vs {r.b}")]
        if mx:
            dc = design_c_value(p["claims"][cid]["design_c"])
            row.append("--" if dc is None else signed(dc))
        rows.append(row + [f"{r.jsd_a:.4f}", f"{r.jsd_b:.4f}", signed(r.rel), ci(r.lo, r.hi),
                           f"{r.share_a_better:.0f}", result_word(r.verdict)])
    rows.append(["--"])
    for a, b, what in descriptive:
        r = contrast(claims, extra, a, b)
        row = ["--", esc(what), esc(f"{a} vs {b}")] + (["--"] if mx else [])
        rows.append(row + [f"{r.jsd_a:.4f}", f"{r.jsd_b:.4f}", signed(r.rel), ci(r.lo, r.hi),
                           f"{r.share_a_better:.0f}", "descriptive"])
    return rows


# ---------------------------------------------------------------- main
def main():
    TAB.mkdir(parents=True, exist_ok=True)

    # ======== Brazil
    cl, ex, mm, p = results("br")
    n = int(cl.n.iloc[0])
    assert (cl.n == n).all() and (ex.n == n).all()
    c_ids = [i for i in cl.index if i.startswith("C")]
    conf = int((cl.loc[c_ids, "verdict"] == "CONFIRMED").sum())
    write_table(
        "tab_final2024",
        ["", "Claim from 2010--2023", "Contrast", "JSD a", "JSD b", "Change \\%", "95\\% CI (towns)",
         "a better (\\%)", "Result"],
        table_rows(cl, ex, p, [("INLA-scaled", "B4s", "Scaled INLA instead of B4s"),
                               ("M1-noONI", "B4s", "Local weather without ONI"),
                               ("INLA-scaled-trends", "S2", "Scaled INLA + Trends instead of S2")]),
        r"l>{\raggedright\arraybackslash}p{5.4cm}>{\raggedright\arraybackslash}p{3.8cm}rrrrrrl",
        f"Final test on 2024, Brazil: one fold (train 2010--2023, test 2024), {n} municipality-years. Claims and "
        f"rules were fixed in a protocol committed before the run ({p['date']}). Change = relative change in mean "
        "JSD of model a against model b; a negative change means that model a has less error. Interval: "
        "municipality bootstrap (2{,}000 replicates); a single test year gives no year interval. "
        "``a better'' = share of municipalities in which model a has the lower JSD.",
        "tab:final2024",
        "H1 is the pre-registered climate hypothesis: it was already not supported on 2010--2023, so 2024 is "
        "reported as a sign check only. Rows below the rule are descriptive (not claims).")

    num("finProtocolDate", p["date"])
    num("finN", str(n))
    num("finConfirmed", str(conf))
    num("finClaims", str(len(c_ids)))
    failed = [i for i in c_ids if cl.loc[i, "verdict"] != "CONFIRMED"]
    num("finFailedClaims", "; ".join(f"{i} ({esc(p['claims'][i]['claim'])})" for i in failed) if failed else "none")
    r = cl.loc["C1"]
    assert (r.a, r.b, r.verdict) == ("S2", "B4s", "CONFIRMED")
    num("finJsdSTwo", f"{r.jsd_a:.4f}")
    num("finJsdBase", f"{r.jsd_b:.4f}")
    num("finTrendsGain", mag(r.rel, "less"))
    num("finTrendsCI", ci_words(r.lo, r.hi))
    num("finTrendsShare", f"{r.share_a_better:.0f}")
    num("finPeakSTwo", f"{mm.loc['S2', 'peak_err']:.2f}")
    num("finPeakBase", f"{mm.loc['B4s', 'peak_err']:.2f}")
    r = cl.loc["C7"]
    assert (r.a, r.b, r.verdict) == ("S2-wy", "S2", "CONFIRMED")
    num("finWyLoss", mag(r.rel, "more"))
    num("finWyCI", ci_words(r.lo, r.hi))
    num("finJsdWy", f"{r.jsd_a:.4f}")
    r = cl.loc["C2"]
    assert r.verdict == "CONFIRMED"
    num("finInlaTrendsGain", mag(r.rel, "less"))
    r = contrast(cl, ex, "INLA-scaled", "B4s")          # 2010-2023: scaled INLA had less error than B4s
    num("finInlaLoss", mag(r.rel, "more"))
    num("finInlaCI", ci_words(r.lo, r.hi))
    num("finJsdInla", f"{r.jsd_a:.4f}")
    r = contrast(cl, ex, "INLA-scaled-trends", "S2")
    num("finInlaTrendsVsSTwo", mag(r.rel, "more"))
    num("finInlaTrendsVsSTwoCI", ci_words(r.lo, r.hi))
    r = cl.loc["H1"]                                     # small, mixed: interval just below zero
    assert (r.a, r.b) == ("M1", "B4s") and r.hi < 0 and r.hi > -1.0, "H1 is no longer 'just below zero'"
    num("finWeatherGain", mag(r.rel, "less"))
    num("finWeatherCI", ci_words(r.lo, r.hi))
    num("finWeatherShare", f"{r.share_a_better:.0f}")
    r = cl.loc["C3"]
    assert r.verdict == "CONFIRMED" and r.lo < 0 < r.hi
    num("finWeatherOnTrends", f"{abs(r.rel):.1f}")
    num("finWeatherOnTrendsDir", "less" if r.rel < 0 else "more")
    num("finJsdState", f"{mm.loc['S1', 'jsd']:.4f}")

    # ======== Mexico
    cl, ex, mm, p = results("mx")
    n = int(cl.n.iloc[0])
    assert (cl.n == n).all() and (ex.n == n).all()
    conf = int((cl.verdict == "CONFIRMED").sum())
    write_table(
        "tab_final2024_mx",
        ["", "Claim from Mexico 2017--2023", "Contrast", "Design C \\%", "JSD a", "JSD b", "2024 change \\%",
         "95\\% CI (states)", "a better (\\%)", "Result"],
        table_rows(cl, ex, p, [("INLA-scaled-clim15trends", "S2", "Scaled INLA + Trends + weather instead of S2"),
                               ("M1-noONI", "B4s", "Local weather without ONI"),
                               ("S2C-noONI", "S2", "Local weather on top of Trends")], mx=True),
        r"l>{\raggedright\arraybackslash}p{6.6cm}>{\raggedright\arraybackslash}p{4.0cm}rrrrrrrl",
        f"Final test on 2024, Mexico: one fold (train 2017--2023, test 2024), {n} state-years. Claims were "
        "taken from the contrasts that were clear in Mexico design C and fixed in a protocol committed before "
        f"the run ({p['date']}). Change = relative change in mean JSD of model a against model b; a negative "
        "change means that model a has less error. Interval: state bootstrap (2{,}000 replicates).",
        "tab:final2024mx",
        "C7 (wrong-year control) was added from the Brazil study and has no design-C value. Rows below the rule "
        f"are descriptive (not claims). With {n} states the intervals are wide.")

    num("mxProtocolDate", p["date"])
    num("mxN", str(n))
    m = re.search(r"(\d+) of the (\d+) states have", p["text"])
    assert m and int(m.group(1)) == n
    num("mxStates", m.group(2))
    m = re.search(r"train (\d{4})\D(\d{4}), test 2024", p["text"])
    num("mxTrainYears", f"{m.group(1)}--{m.group(2)}")
    num("mxTrainYearsN", str(int(m.group(2)) - int(m.group(1)) + 1))
    num("mxConfirmed", str(conf))
    num("mxClaims", str(len(cl)))
    r = cl.loc["C1"]
    assert (r.a, r.b, r.verdict) == ("S2", "B4s", "CONFIRMED")
    num("mxJsdSTwo", f"{r.jsd_a:.4f}")
    num("mxJsdBase", f"{r.jsd_b:.4f}")
    num("mxTrendsGain", mag(r.rel, "less"))
    num("mxTrendsCI", ci_words(r.lo, r.hi))
    num("mxTrendsShare", f"{r.share_a_better:.0f}")
    num("mxTrendsGainDesignC", mag(design_c_value(p["claims"]["C1"]["design_c"]), "less"))
    r = cl.loc["C2"]
    assert r.verdict == "CONFIRMED"
    num("mxInlaTrendsGain", mag(r.rel, "less"))
    r = cl.loc["C7"]                                     # the wrong-year control did NOT pass
    assert (r.a, r.b, r.verdict) == ("S2-wy", "S2", "NOT CONFIRMED") and r.rel > 0 and r.lo < 0 < r.hi
    num("mxWyLoss", mag(r.rel, "more"))
    num("mxWyCI", ci_words(r.lo, r.hi))
    failed = [i for i in cl.index if cl.loc[i, "verdict"] != "CONFIRMED"]
    num("mxFailedClaims", ", ".join(failed))
    r = contrast(cl, ex, "INLA-scaled-clim15trends", "S2")
    num("mxInlaTrendsClimVsSTwo", mag(r.rel, "more"))
    num("mxInlaTrendsClimVsSTwoCI", ci_words(r.lo, r.hi))
    r = contrast(cl, ex, "S2C-noONI", "S2")
    num("mxWeatherOnTrends", mag(r.rel, "more"))
    num("mxWeatherOnTrendsCI", ci_words(r.lo, r.hi))

    (OUT / "numbers_2024.tex").write_text(
        "% generated by scripts/make_final2024_tables.py -- do not edit\n" +
        "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in sorted(NUM.items())))
    print(f"wrote tab_final2024.tex, tab_final2024_mx.tex and {len(NUM)} numbers into {OUT}")


if __name__ == "__main__":
    main()
