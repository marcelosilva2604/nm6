"""Validity of each candidate on DEVELOPMENT data only (2016-2017, primary population: residents, >= 22 weeks).

Codes follow the validity rules in config/validity_rules.csv. Nothing is removed here:
the script reports valid percentage, the share in the most frequent category and the non-informative share among
neonatal deaths and survivors.
"""
import csv
from pathlib import Path
import polars as pl

ROOT = Path(__file__).resolve().parents[1]
(ROOT / "outputs").mkdir(exist_ok=True)
with open(ROOT / "config" / "validity_rules.csv", encoding="utf-8") as fh:
    RULES = {r["variable"]: r["valid"] for r in csv.DictReader(fh)}
with open(ROOT / "outputs" / "predictor_list.csv", encoding="utf-8") as fh:
    CAND = [(r["variable"], r["role"], r["block"]) for r in csv.DictReader(fh)
            if r["role"] in ("predictor", "race_block", "exploratory")]


# Structural "not applicable" codes are information, not missing data (first birth, no infertility treatment,
# vaginal birth, singleton), so they count as valid here.
NOT_APPLICABLE = {"ILLB_R11": "88", "ILP_R11": "88", "RF_ART": "X", "RF_DRG": "X", "ME_TRIAL": "X", "SETORDER_R": "9", "APGAR10": "88"}


def is_valid(name, spec):
    if name in NOT_APPLICABLE:
        spec = spec + "," + NOT_APPLICABLE[name]
    c = pl.col(name)
    if spec == "@text":
        return c != ""
    num = c.cast(pl.Float64, strict=False)
    expr = pl.lit(False)
    for part in spec.split(","):
        a, sep, b = part.partition("-")
        if sep:
            expr = expr | num.is_between(float(a), float(b)).fill_null(False)
        else:
            expr = expr | (c == part)
    return expr


def load(year):
    ga = pl.col("OEGEST_COMB").cast(pl.Int32, strict=False)
    age = pl.col("AGEDX").cast(pl.Int32, strict=False)
    cols = [n for n, _, _ in CAND] + ["BWTIMP"]
    t = pl.scan_parquet(ROOT / "data" / "births" / f"births_{year}.parquet").filter(pl.col("RESTATUS") != "4")
    flow = t.select(residents=pl.len(), ga_unknown=(~ga.is_between(17, 47)).fill_null(True).sum(),
                    under_22=ga.is_between(17, 21).fill_null(False).sum()).collect().row(0, named=True)
    d = (t.filter(ga.is_between(22, 47))
         .select([pl.col(c) for c in cols] + [(pl.col("matched") & (age <= 27)).fill_null(False).alias("death")])
         .collect())
    # Same transforms as training: plurality >= 4 grouped; birth order "9" is unknown (not applicable) only for multiples.
    d = d.with_columns(pl.when(pl.col("DPLURAL") == "5").then(pl.lit("4")).otherwise(pl.col("DPLURAL")).alias("DPLURAL"))
    d = d.with_columns(pl.when((pl.col("SETORDER_R") == "9") & (pl.col("DPLURAL") != "1")).then(pl.lit("")).otherwise(pl.col("SETORDER_R")).alias("SETORDER_R"))
    # Birth weight imputed by NCHS (uses race) is treated as missing.
    d = d.with_columns(pl.when(pl.col("BWTIMP") == "1").then(pl.lit("")).otherwise(pl.col("BRTHWGT")).alias("BRTHWGT"))
    print(year, flow, "primary population:", d.height, "neonatal deaths:", d["death"].sum(), flush=True)
    return d.drop("BWTIMP")


d = pl.concat([load(y) for y in (2016, 2017)])
deaths = d["death"].sum()
rows = []
for name, role, block in CAND:
    v = d.select("death", valid=is_valid(name, RULES[name]), value=pl.col(name))
    ok = v.filter("valid")
    top = ok["value"].value_counts(sort=True)
    rows.append({
        "variable": name, "role": role, "block": block,
        "valid_pct": round(100 * ok.height / d.height, 2),
        "top_category_pct": round(100 * top["count"][0] / ok.height, 2) if ok.height else None,
        "levels": top.height,
        "noninformative_pct_deaths": round(100 * (~v.filter("death")["valid"]).sum() / deaths, 2),
        "noninformative_pct_survivors": round(100 * (~v.filter(~pl.col("death"))["valid"]).sum() / (d.height - deaths), 2),
    })
r = pl.DataFrame(rows)
r.write_csv(ROOT / "outputs" / "validity_development.csv")
pl.Config.set_tbl_rows(100); pl.Config.set_tbl_cols(10)
print("total", d.height, "deaths", deaths)
print("--- valid < 70%:", r.filter(pl.col("valid_pct") < 70).select("variable", "role", "valid_pct"))
print("--- missingness differs by outcome (>= 5 points):",
      r.filter((pl.col("noninformative_pct_deaths") - pl.col("noninformative_pct_survivors")).abs() >= 5)
       .select("variable", "role", "noninformative_pct_deaths", "noninformative_pct_survivors"))
print("--- predictors with one category > 95%:",
      r.filter((pl.col("top_category_pct") > 95) & (pl.col("role") == "predictor")).select("variable", "top_category_pct"))
