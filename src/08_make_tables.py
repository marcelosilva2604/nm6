"""LaTeX tables for the manuscript, generated from outputs/ (never typed by hand)."""
from pathlib import Path
import polars as pl

ROOT = Path(__file__).resolve().parents[1]
(ROOT / "outputs").mkdir(exist_ok=True)
OUT, TAB = ROOT / "outputs", ROOT / "results" / "tables"
TAB.mkdir(parents=True, exist_ok=True)
n = lambda x: f"{int(x):,}"
pc = lambda x: f"{x:.1f}\\%"


def write(name, caption, label, spec, header, rows, note=""):
    body = "\n".join(" & ".join(r) + r" \\" for r in rows)
    (TAB / f"{name}.tex").write_text(
        "\\begin{table}[htbp]\n\\centering\n\\small\n"
        f"\\caption{{{caption}}}\\label{{{label}}}\n\\begin{{tabular}}{{{spec}}}\n\\toprule\n"
        + " & ".join(header) + " \\\\\n\\midrule\n" + body + "\n\\bottomrule\n\\end{tabular}\n"
        + (f"\\par\\smallskip\\footnotesize {note}\n" if note else "") + "\\end{table}\n")


f = pl.read_csv(OUT / "cohort_flow.csv")
rows = [[str(r["year"]), n(r["records"]), n(r["records"] - r["residents"]), n(r["ga_unknown"]), n(r["under_22"]),
         n(r["population"]), n(r["neonatal_deaths"]), f"{1000 * r['neonatal_deaths'] / r['population']:.2f}"]
        for r in f.iter_rows(named=True)]
t = f.sum().row(0, named=True)
rows.append(["Total", n(t["records"]), n(t["records"] - t["residents"]), n(t["ga_unknown"]), n(t["under_22"]),
             n(t["population"]), n(t["neonatal_deaths"]), f"{1000 * t['neonatal_deaths'] / t['population']:.2f}"])
write("flow", "Cohort flow by birth year, United States, 2016-2023", "tab:flow", "lrrrrrrr",
      ["Year", "Records", "Foreign", "GA unknown", "GA $<$22", "Analyzed", "Deaths", "Rate"], rows,
      "Foreign: residents of other countries. GA: obstetric estimate of gestational age, in weeks. "
      "Deaths: neonatal deaths (0-27 days) among analyzed births. Rate: per 1,000 analyzed births.")

order = ["Non-Hispanic White", "Non-Hispanic Black", "Hispanic", "Non-Hispanic Asian", "Other or unknown", "All"]
rows = []
for name, title in (("development", "Development, 2016-2017"), ("test", "Test, 2019-2023")):
    d = pl.read_csv(OUT / f"{name}_characteristics.csv")
    rows.append([("" if name == "development" else "\\midrule ") + f"\\multicolumn{{7}}{{l}}{{\\textit{{{title}}}}}"])
    for g in order:
        r = d.filter(pl.col("group") == g).row(0, named=True)
        rows.append([g, n(r["births"]), n(r["deaths"]), f"{1000 * r['deaths'] / r['births']:.2f}",
                     pc(100 * r["preterm"]), pc(100 * r["lbw"]), pc(100 * r["low_apgar"])])
write("characteristics", "Development and test cohorts by maternal race and Hispanic origin", "tab:char", "lrrrrrr",
      ["Group", "Births", "Deaths", "Rate", "Preterm", "LBW", "Apgar $<$7"], rows,
      "Rate: neonatal deaths per 1,000 births. Preterm: below 37 weeks. LBW: birth weight below 2,500 g. "
      "Apgar $<$7: 5-minute score. Percentages use records with the item known.")

v = pl.read_csv(OUT / "validity_development.csv")
names = {"FAGECOMB": "Father's age", "FEDUC": "Father's education", "PRECARE": "Month prenatal care began",
         "PREVIS": "Number of prenatal visits", "WTGAIN": "Gestational weight gain", "APGAR5": "5-minute Apgar score"}
rows = []
for k, label in names.items():
    r = v.filter(pl.col("variable") == k).row(0, named=True)
    rows.append([label, pc(r["noninformative_pct_deaths"]), pc(r["noninformative_pct_survivors"])])
write("missing", "Unknown or not stated values by outcome, development cohorts (2016-2017)", "tab:missing", "lrr",
      ["Variable", "Neonatal deaths", "Survivors"], rows)
print("tables written")

if not (OUT / "development_results.csv").exists():
    raise SystemExit("no development results yet: development table not written")
m = pl.read_csv(OUT / "development_results.csv", infer_schema_length=None)
labels = {"catboost": "CatBoost", "xgboost": "XGBoost", "lightgbm": "LightGBM", "linear_svm": "Linear SVM",
          "random_forest": "Random forest", "decision_tree": "Decision tree", "mlp": "Multilayer perceptron",
          "logistic": "Logistic regression", "naive_bayes": "Naive Bayes"}
order = m.group_by("algorithm").agg(x=pl.col("auc_pr").mean()).sort("x", descending=True)["algorithm"]
rows = []
for a in order:
    for spec, name in ((1, "With"), (2, "Without")):
        r = m.filter((pl.col("algorithm") == a) & (pl.col("spec") == spec)).row(0, named=True)
        rows.append([labels[a] if spec == 1 else "", name, f"{r['auc_pr']:.3f}", f"{r['auc_roc']:.3f}",
                     pc(100 * r["sensitivity_top1pct"]), pc(100 * r["ppv_top1pct"]), f"{r['calibration_slope']:.2f}",
                     f"{r['observed_over_expected']:.2f}"])
write("development", "Temporal validation within the development cohorts: models fitted on 2016 births and evaluated on 2017 births", "tab:dev",
      "llrrrrrr", ["Algorithm", "Race", "AUC-PR", "AUROC", "Sens.", "PPV", "Slope", "O/E"], rows,
      "Sens. and PPV: among the 1\\% of births with the highest predicted risk. Slope: calibration slope. "
      "O/E: observed-to-expected ratio. Race: maternal and paternal race and Hispanic origin included or not.")
print("development table written")
