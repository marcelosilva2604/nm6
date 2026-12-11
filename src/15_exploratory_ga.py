"""Post hoc, exploratory: why calibration by group changes without race.
Mortality by gestational age and birth weight within maternal group (2016-2017), and observed/expected by the same
strata in the test years, using the predictions saved by the single test run."""
import json
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[1]
(ROOT / "outputs").mkdir(exist_ok=True)
GROUPS = {"1": "NH White", "2": "NH Black", "7": "Hispanic", "4": "NH Asian"}


def load(years):
    cols = ["MRACEHISP", "OEGEST_COMB", "BRTHWGT", "neonatal", "matched", "AGEDX"]
    parts = []
    for yr in years:
        lf = pl.scan_parquet(ROOT / "data" / "births" / f"births_{yr}.parquet")
        names = lf.collect_schema().names()
        d = (lf.filter((pl.col("RESTATUS") != "4") & pl.col("OEGEST_COMB").cast(pl.Int32, strict=False).is_between(22, 47))
             .select([c for c in cols if c in names]).collect())
        parts.append(d)
    return pl.concat(parts, how="diagonal_relaxed")


def strata(d):
    ga = d["OEGEST_COMB"].cast(pl.Int32).to_numpy()
    bw = d["BRTHWGT"].cast(pl.Int32, strict=False).fill_null(9999).to_numpy()
    out = {"GA 22-27": ga <= 27, "GA 28-31": (ga >= 28) & (ga <= 31), "GA 32-36": (ga >= 32) & (ga <= 36),
           "GA 37 or more": ga >= 37, "BW under 1000": bw < 1000, "BW 1000-1499": (bw >= 1000) & (bw < 1500),
           "BW 1500-2499": (bw >= 1500) & (bw < 2500), "BW 2500 or more": (bw >= 2500) & (bw != 9999)}
    return out


# death flag of the saved predictions is the reference for alignment
z = np.load(ROOT / "data" / "frozen" / "test_predictions.npz")
dev, test = load([2016, 2017]), load(range(2019, 2024))
assert test.height == z["death"].size and (test["MRACEHISP"].to_numpy().astype("U1") == z["group"]).all()
src = (ROOT / "src" / "06_train_development.py").read_text()
death_col = "neonatal" if "neonatal" in dev.columns else None
if death_col:
    ydev = dev[death_col].cast(pl.Int8).to_numpy().astype(bool)
else:
    ydev = ((dev["matched"].cast(pl.Int8) == 1) & (dev["AGEDX"].cast(pl.Int32, strict=False) <= 27)).fill_null(False).to_numpy()
assert ydev.sum() == 22163, ydev.sum()
res = {"development_rate_per_1000": [], "test_observed_expected": []}
gdev = dev["MRACEHISP"].to_numpy().astype("U1")
for name, m in strata(dev).items():
    for code, g in GROUPS.items():
        k = m & (gdev == code)
        res["development_rate_per_1000"].append({"stratum": name, "group": g, "births": int(k.sum()),
                                                 "deaths": int(ydev[k].sum()), "rate": 1000 * float(ydev[k].mean())})
y, p1, p2, g = z["death"], z["p1"], z["p2"], z["group"]
for name, m in strata(test).items():
    for code, gn in GROUPS.items():
        k = m & (g == code)
        res["test_observed_expected"].append({"stratum": name, "group": gn, "deaths": int(y[k].sum()),
                                              "oe_with": float(y[k].sum() / p1[k].sum()),
                                              "oe_without": float(y[k].sum() / p2[k].sum())})
(ROOT / "outputs" / "exploratory_ga.json").write_text(json.dumps(res, indent=1))
for r in res["development_rate_per_1000"]:
    print("dev", r["stratum"], r["group"], r["deaths"], round(r["rate"], 2))
for r in res["test_observed_expected"]:
    print("test", r["stratum"], r["group"], r["deaths"], round(r["oe_with"], 3), round(r["oe_without"], 3))
