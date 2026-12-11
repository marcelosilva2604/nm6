"""Tables of the test results, generated from outputs/ (never typed by hand)."""
import json
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[1]
(ROOT / "outputs").mkdir(exist_ok=True)
OUT, TAB = ROOT / "outputs", ROOT / "results" / "tables"
TAB.mkdir(parents=True, exist_ok=True)
read = lambda f: json.loads((OUT / f).read_text())
G = ["NH White", "NH Black", "Hispanic", "NH Asian"]
NAME = {"NH White": "Non-Hispanic White", "NH Black": "Non-Hispanic Black", "Hispanic": "Hispanic", "NH Asian": "Non-Hispanic Asian",
        "All": "All", "NH AIAN": "Non-Hispanic AIAN", "NH NHOPI": "Non-Hispanic NHOPI", "NH multiracial": "Non-Hispanic multiracial",
        "Origin unknown": "Origin unknown"}
n = lambda x: f"{int(x):,}"
pc = lambda x: f"{100 * x:.1f}"
signed = lambda x: f"${100 * x:+.2f}$"
ci = lambda v: f"${100 * v[0]:+.2f}$ to ${100 * v[1]:+.2f}$"
test = read("test_results.json")
cell = lambda r, g, s, yr="all": next(c for c in r["cells"] if c["group"] == g and c["spec"] == s and c["year"] == yr)


def write(name, caption, label, spec, header, rows, note="", size="\\small"):
    body = "\n".join(r if isinstance(r, str) else " & ".join(r) + r" \\" for r in rows)
    (TAB / f"{name}.tex").write_text(
        "\\begin{table}[htbp]\n\\centering\n" + size + "\n\\setlength{\\tabcolsep}{4pt}\n"
        f"\\caption{{{caption}}}\\label{{{label}}}\n\\begin{{tabular}}{{{spec}}}\n\\toprule\n"
        + " & ".join(header) + " \\\\\n\\midrule\n" + body + "\n\\bottomrule\n\\end{tabular}\n"
        + (f"\\par\\smallskip\\parbox{{\\linewidth}}{{\\footnotesize {note}}}\n" if note else "") + "\\end{table}\n")


# Primary contrast
rows = []
for g in G:
    p = test["primary"][g]
    a, b = cell(test, g, 1)["0.01"], cell(test, g, 2)["0.01"]
    rows.append([NAME[g], n(p["deaths"]), pc(p["sensitivity_with_race"]), pc(p["sensitivity_without_race"]),
                 f"{signed(p['difference'])} ({ci(p['ci98.75'])})", f"{a['alerts_per_1000']:.1f} / {b['alerts_per_1000']:.1f}",
                 f"{pc(a['ppv'])} / {pc(b['ppv'])}"])
write("primary", "Deaths identified among the 1\\% of births at highest predicted risk, with and without race and ethnicity, 2019-2023",
      "tab:primary", "lrrrlrr", ["Maternal group", "Deaths", "With", "Without", "Difference (98.75\\% CI)", "Alerts", "PPV"], rows,
      "With and Without: sensitivity (\\%) of the specification with or without maternal and paternal race and Hispanic origin. "
      "Difference: without minus with, in percentage points; prespecified margin $\\pm$2. Alerts: flagged births per 1,000 births of the group "
      "(with / without). PPV: positive predictive value, \\% (with / without).", "\\footnotesize")

# Calibration
rows = []
for g in ["All", *G]:
    a, b = cell(test, g, 1), cell(test, g, 2)
    d = test["calibration_difference"][g]
    rows.append([NAME[g], f"{a['oe']:.2f}", f"{b['oe']:.2f}", f"${a['intercept_offset']:+.2f}$", f"${b['intercept_offset']:+.2f}$",
                 f"{a['slope']:.2f}", f"{b['slope']:.2f}", f"${abs(np.log(b['oe'])) - abs(np.log(a['oe'])):+.3f}$ (${d[0]:+.3f}$ to ${d[1]:+.3f}$)"])
write("calibration", "Calibration by maternal group in the test cohorts, 2019-2023", "tab:calibration", "lrrrrrrl",
      ["Group", "\\multicolumn{2}{c}{O/E}", "\\multicolumn{2}{c}{Intercept}", "\\multicolumn{2}{c}{Slope}", "$\\Delta|\\ln \\mathrm{O/E}|$"],
      [" & With & Without & With & Without & With & Without & (95\\% CI) \\\\\n\\midrule"] + rows,
      "O/E: observed-to-expected deaths; values below 1 indicate overestimated risk. Intercept: calibration-in-the-large with the slope fixed at 1. "
      "$\\Delta|\\ln \\mathrm{O/E}|$: without minus with; positive values indicate that the specification without race is further from 1.", "\\footnotesize")

# Sensitivity analyses
analyses = [("Primary analysis", test), ("Without Apgar score", read("sens_no_apgar.json")),
            ("Unknown values imputed", read("sens_imputed.json")), ("34 weeks or more", read("sens_ga34.json")), ("All live births", read("sens_all_births.json")),
            ("Imputed maternal race excluded", read("sens_no_imputed_race.json")),
            ("Implausible weight and age excluded", read("sens_plausible.json"))]
rows = []
for label, r in analyses:
    row = [label]
    for g in G:
        p = r["primary"][g]
        mark = {"no relevant difference": "", "inconclusive": "$^{a}$", "relevant difference": "$^{b}$"}[p["verdict"]]
        row.append(f"{signed(p['difference'])}{mark}")
    row.append(f"{cell(r, 'NH Black', 1)['oe']:.2f} / {cell(r, 'NH Black', 2)['oe']:.2f}")
    row.append(f"{pc(cell(r, 'All', 1)['0.01']['sensitivity'])}")
    rows.append(row)
write("sensitivity", "Sensitivity analyses: difference in sensitivity at the 1\\% capacity (percentage points, without minus with race)",
      "tab:sens", "lrrrrrr", ["Analysis", "White", "Black", "Hispanic", "Asian", "O/E Black", "Sens. all"], rows,
      "$^{a}$98.75\\% interval crosses the $\\pm$2 point margin (inconclusive). $^{b}$Interval entirely outside the margin. "
      "O/E Black: observed-to-expected ratio for non-Hispanic Black mothers (with / without race). Sens. all: overall sensitivity (\\%) "
      "of the specification with race. All analyses other than the primary were run after the test cohorts had been opened.", "\\footnotesize")

# Test cohort by group
rows = []
for g in [*G, "NH AIAN", "NH NHOPI", "NH multiracial", "Origin unknown", "All"]:
    c = cell(test, g, 1)
    rows.append([NAME[g], n(c["births"]), n(c["deaths"]), f"{1000 * c['deaths'] / c['births']:.2f}"])
write("testgroups", "Test cohorts (2019-2023) by maternal group", "tab:testgroups", "lrrr", ["Group", "Births", "Deaths", "Rate"], rows,
      "Rate: neonatal deaths per 1,000 births. AIAN: American Indian or Alaska Native; NHOPI: Native Hawaiian or Other Pacific Islander.")

# Supplement: by year
rows = []
for g in ["All", *G]:
    for yr in range(2019, 2024):
        a, b = cell(test, g, 1, yr), cell(test, g, 2, yr)
        rows.append([NAME[g] if yr == 2019 else "", str(yr), n(a["deaths"]), pc(a["0.01"]["sensitivity"]), pc(b["0.01"]["sensitivity"]),
                     f"{a['oe']:.2f}", f"{b['oe']:.2f}", f"{a['auc_pr']:.3f}", f"{b['auc_pr']:.3f}"])
write("years", "Results by test year", "tab:years", "llrrrrrrr",
      ["Group", "Year", "Deaths", "Sens. with", "Sens. without", "O/E with", "O/E without", "PR with", "PR without"], rows,
      "Sens.: sensitivity (\\%) at the 1\\% capacity. PR: area under the precision-recall curve.", "\\scriptsize")

# Supplement: other capacities and thresholds
rows = []
for g in ["All", *G]:
    for key, lab in (("0.05", "5\\% capacity"), ("0.1", "10\\% capacity"), ("threshold_2018", "1\\% threshold of 2018"), ("youden_2018", "Youden threshold of 2018")):
        a, b = cell(test, g, 1)[key], cell(test, g, 2)[key]
        rows.append([NAME[g] if key == "0.05" else "", lab, pc(a["sensitivity"]), pc(b["sensitivity"]),
                     f"{a['alerts_per_1000']:.1f}", f"{b['alerts_per_1000']:.1f}"])
write("thresholds", "Other capacities and frozen thresholds, 2019-2023", "tab:thresholds", "llrrrr",
      ["Group", "Rule", "Sens. with", "Sens. without", "Alerts with", "Alerts without"], rows,
      "Alerts: flagged births per 1,000 births.", "\\scriptsize")

rows = []
for r in read("sens_age_at_death.json")["rows"]:
    rows.append([{"day 0": "0", "days 1-6": "1-6", "days 7-27": "7-27"}[r["age"]], NAME[r["group"]], n(r["deaths"]), pc(r["with"]), pc(r["without"])])
write("agedeath", "Sensitivity at the 1\\% capacity by age at death, 2019-2023", "tab:age", "llrrr",
      ["Age (days)", "Group", "Deaths", "With", "Without"], rows, size="\\scriptsize")

ex = read("exploratory_ga.json")
rows = []
for r in ex["development_rate_per_1000"]:
    t = next(x for x in ex["test_observed_expected"] if x["stratum"] == r["stratum"] and x["group"] == r["group"])
    rows.append([r["stratum"].replace("GA ", "Weeks ").replace("BW ", "Weight (g) "), NAME[r["group"]], n(r["deaths"]),
                 f"{r['rate']:.2f}", f"{t['oe_with']:.2f}", f"{t['oe_without']:.2f}"])
write("strata", "Exploratory: neonatal mortality (2016-2017) and observed-to-expected ratio (2019-2023) by gestational age and birth weight",
      "tab:strata", "llrrrr", ["Stratum", "Group", "Deaths 2016-17", "Rate 2016-17", "O/E with", "O/E without"], rows,
      "Rate: per 1,000 births of the stratum and group.", "\\scriptsize")

rows = []
for r in read("sens_alerts_by_ga.json")["rows"]:
    rows.append([NAME[r["group"]], r["ga"], n(r["alerts_with"]), n(r["alerts_without"]), n(r["gained"]), n(r["gained_deaths"]),
                 n(r["lost"]), n(r["lost_deaths"])])
write("alerts", "Alerts gained and lost without race and ethnicity, by gestational age (weeks), 2019-2023", "tab:alerts", "llrrrrrr",
      ["Group", "Weeks", "With", "Without", "Gained", "Deaths", "Lost", "Deaths"], rows, size="\\scriptsize")

rec = read("sensitivity_recal.json") if (OUT / "sensitivity_recal.json").exists() else read("sens_sequential_recalibration.json")
rows = []
for g in ["All", *G]:
    v = {r["spec"]: r["oe"] for r in rec["pooled"] if r["group"] == g}
    rows.append([NAME[g], f"{cell(test, g, 1)['oe']:.2f}", f"{cell(test, g, 2)['oe']:.2f}", f"{v[1]:.2f}", f"{v[2]:.2f}"])
write("recalibration", "Observed-to-expected ratio with the frozen calibration and with sequential recalibration, 2019-2023",
      "tab:recal", "lrrrr", ["Group", "Frozen, with", "Frozen, without", "Sequential, with", "Sequential, without"], rows,
      "Sequential: each test year recalibrated on all earlier years from 2018, for all births together.", "\\footnotesize")

nice = {"APGAR5": "5-minute Apgar score", "BRTHWGT": "Birth weight", "OEGEST_COMB": "Gestational age", "FAGECOMB": "Father's age",
        "PREVIS": "Number of prenatal visits", "SEX": "Sex", "PRECARE": "Month prenatal care began", "RDMETH_REC": "Delivery method",
        "ILLB_R11": "Interval since last live birth", "PWGT_R": "Prepregnancy weight", "PAY_REC": "Payment source", "MAGER": "Maternal age",
        "DWGT_R": "Weight at delivery", "MEDUC": "Maternal education", "ATTEND": "Birth attendant", "CIG_0": "Cigarettes before pregnancy",
        "DPLURAL": "Plurality", "MRACE31": "Mother's race", "FRACE31": "Father's race", "MHISP_R": "Mother's Hispanic origin",
        "FHISP_R": "Father's Hispanic origin"}
shap = read("shap_2018.json")
keys = list(shap["2"])[:12]
rows = [[nice.get(k, k), f"{shap['1'].get(k, 0):.3f}", f"{shap['2'][k]:.3f}"] for k in keys]
for k in ["MRACE31", "FRACE31", "MHISP_R", "FHISP_R"]:
    rows.append([nice[k], f"{shap['1'][k]:.3f}", "not included"])
write("shap", "Mean absolute SHAP value (log-odds) in a random sample of 200,000 births of 2018", "tab:shap", "lrr",
      ["Predictor", "With race", "Without race"], rows, size="\\footnotesize")
# Figures are produced by 21_figures.py
