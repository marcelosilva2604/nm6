"""Variable-by-variable audit of the numeric predictors on development data (2016-2017, primary population).

For each: codes removed as non-informative (with counts), and the range and extremes of what is kept.
Also cross-checks birth weight against gestational age. No outcome is read.
"""
import csv
from pathlib import Path
import polars as pl

ROOT = Path(__file__).resolve().parents[1]
(ROOT / "outputs").mkdir(exist_ok=True)
ns = {"__file__": str(ROOT / "src" / "03_validity_development.py")}
exec((ROOT / "src" / "03_validity_development.py").read_text().split("d = pl.concat(")[0], ns)
RULES, is_valid = ns["RULES"], ns["is_valid"]
NUMERIC = ("MAGER FAGECOMB PRIORLIVE PRIORDEAD PRIORTERM PREVIS PRECARE BMI PWGT_R DWGT_R WTGAIN "
           "CIG_0 CIG_1 CIG_2 CIG_3 OEGEST_COMB BRTHWGT APGAR5").split()

d = pl.concat([
    pl.scan_parquet(ROOT / "data" / "births" / f"births_{y}.parquet")
    .filter((pl.col("RESTATUS") != "4") & pl.col("OEGEST_COMB").cast(pl.Int32, strict=False).is_between(22, 47))
    .select(NUMERIC + ["BWTIMP"]).collect() for y in (2016, 2017)])
d = d.with_columns(pl.when(pl.col("BWTIMP") == "1").then(pl.lit("9999")).otherwise(pl.col("BRTHWGT")).alias("BRTHWGT"))
rows = []
for v in NUMERIC:
    ok = d.select(is_valid(v, RULES[v])).to_series()
    removed = d.filter(~ok)[v].value_counts(sort=True).head(6)
    x = d.filter(ok)[v].cast(pl.Float64)
    q = lambda p: x.quantile(p)
    top = d.filter(ok)[v].cast(pl.Float64).value_counts(sort=True)
    rows.append({"variable": v, "valid_rule": RULES[v], "n_removed": int((~ok).sum()),
                 "removed_codes": "; ".join(f"'{k}'={n}" for k, n in removed.rows()),
                 "min": x.min(), "p0.1": q(0.001), "p1": q(0.01), "median": q(0.5), "p99": q(0.99),
                 "p99.9": q(0.999), "max": x.max(),
                 "n_at_min": int((x == x.min()).sum()), "n_at_max": int((x == x.max()).sum())})
pl.DataFrame(rows).write_csv(ROOT / "outputs" / "numeric_audit.csv")
for r in rows:
    print(f"{r['variable']:12s} removed {r['n_removed']:>8} [{r['removed_codes'][:60]}]")
    print(f"{'':12s} min {r['min']:g} (n={r['n_at_min']}) p1 {r['p1']:g} med {r['median']:g} p99 {r['p99']:g} p99.9 {r['p99.9']:g} max {r['max']:g} (n={r['n_at_max']})")

# Birth weight against gestational age (non-imputed weights only).
ga = pl.col("OEGEST_COMB").cast(pl.Int32)
w = pl.col("BRTHWGT").cast(pl.Int32, strict=False)
k = d.filter((pl.col("BWTIMP") != "1") & w.is_between(227, 8165)).select(ga=ga, w=w)
for label, cond in [("22-27 wk and >= 2500 g", (pl.col("ga") <= 27) & (pl.col("w") >= 2500)),
                    ("28-31 wk and >= 3500 g", pl.col("ga").is_between(28, 31) & (pl.col("w") >= 3500)),
                    (">= 37 wk and < 1000 g", (pl.col("ga") >= 37) & (pl.col("w") < 1000))]:
    base = {"22-27 wk and >= 2500 g": pl.col("ga") <= 27, "28-31 wk and >= 3500 g": pl.col("ga").is_between(28, 31),
            ">= 37 wk and < 1000 g": pl.col("ga") >= 37}[label]
    n, tot = k.filter(cond).height, k.filter(base).height
    print(f"implausible {label}: {n} of {tot} ({100 * n / tot:.2f}%)")
