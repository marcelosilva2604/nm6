"""Sensitivity analyses, all run after the single test.
  16_sensitivity.py reuse    population restrictions, sequential recalibration, age at death (frozen predictions)
  16_sensitivity.py refit    without Apgar score; unknown values imputed
"""
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[1]
ev = {"__file__": str(ROOT / "src" / "14_final_evaluation.py")}
exec((ROOT / "src" / "14_final_evaluation.py").read_text().split('{"levels": levels')[0], ev)
ns, OUT, MODELS, GROUPS = ev["ns"], ev["OUT"], ev["MODELS"], ev["GROUPS"]
TEST = range(2019, 2024)


def extra(years):
    cols = ["MRACEIMP", "OEGEST_COMB", "BRTHWGT", "BWTIMP", "AGEDX", "matched", "APGAR5"]
    parts = [pl.scan_parquet(ROOT / "data" / "births" / f"births_{yr}.parquet")
             .filter((pl.col("RESTATUS") != "4") & pl.col("OEGEST_COMB").cast(pl.Int32, strict=False).is_between(22, 47))
             .select(cols).collect() for yr in years]
    return pl.concat(parts, how="diagonal_relaxed")


def save(name, obj):
    (OUT / f"sens_{name}.json").write_text(json.dumps(obj, indent=1))
    if "primary" in obj:
        print(name, "n", obj["n"], "deaths", obj["deaths"])
        for g, r in obj["primary"].items():
            c = {x["spec"]: x["oe"] for x in obj["cells"] if x["group"] == g and x["year"] == "all"}
            print(f"   {g:9s} diff {100 * r['difference']:+.2f} ci {[round(100 * v, 2) for v in r['ci98.75']]}"
                  f" sens {r['sensitivity_with_race']:.3f}/{r['sensitivity_without_race']:.3f} oe {c[1]:.3f}/{c[2]:.3f}", flush=True)


def reuse():
    z = np.load(MODELS / "test_predictions.npz")
    y, year, group, p = z["death"], z["year"], z["group"], {1: z["p1"], 2: z["p2"]}
    d = extra(TEST)
    age = d["AGEDX"].cast(pl.Int32, strict=False).fill_null(999).to_numpy()
    matched = d["matched"].cast(pl.Int8).to_numpy() == 1
    assert d.height == y.size and ((matched & (age <= 27)) == y).all(), "alignment"
    ga = d["OEGEST_COMB"].cast(pl.Int32).to_numpy()
    bw = d["BRTHWGT"].cast(pl.Int32, strict=False).fill_null(9999).to_numpy()
    bw = np.where(d["BWTIMP"].to_numpy() == "1", 9999, bw)
    imputed = ~np.isin(d["MRACEIMP"].fill_null("").to_numpy().astype("U2"), ["", " "])
    implausible = ((ga <= 27) & (bw >= 2500) & (bw != 9999)) | ((ga >= 28) & (ga <= 31) & (bw >= 3500) & (bw != 9999)) \
        | ((ga >= 37) & (bw < 1000))
    th = {int(s): v["thresholds"] for s, v in json.loads((OUT / "frozen_manifest.json").read_text())["specifications"].items()}
    print("imputed race", int(imputed.sum()), "implausible", int(implausible.sum()), "34+", int((ga >= 34).sum()))
    for name, mask in (("ga34", ga >= 34), ("no_imputed_race", ~imputed), ("plausible", ~implausible)):
        save(name, ev["evaluate"](y[mask], year[mask], group[mask], {s: p[s][mask] for s in p}, th))

    # Age at death: share of deaths among the 1% alerts of each year
    flag = {s: ev["flags"](ev["order_of"](p[s], year), y.size, 0.01) for s in (1, 2)}
    bins = {"day 0": age == 0, "days 1-6": (age >= 1) & (age <= 6), "days 7-27": (age >= 7) & (age <= 27)}
    rows = []
    for label, m in bins.items():
        for code, g in {"all": "All", **GROUPS}.items():
            k = m & y & ((group == code) if code != "all" else True)
            rows.append({"age": label, "group": g, "deaths": int(k.sum()),
                         "with": float(flag[1][k].mean()), "without": float(flag[2][k].mean())})
    save("age_at_death", {"rows": rows})
    for r in rows:
        print("  ", r["age"], r["group"], r["deaths"], round(r["with"], 3), round(r["without"], 3))

    # Alerts that change group of births between specifications, by gestational age (exploratory)
    rows = []
    for code, g in GROUPS.items():
        for label, m in {"22-27": ga <= 27, "28-31": (ga >= 28) & (ga <= 31), "32-36": (ga >= 32) & (ga <= 36), "37+": ga >= 37}.items():
            k = m & (group == code)
            gained, lost = k & flag[2] & ~flag[1], k & flag[1] & ~flag[2]
            rows.append({"group": g, "ga": label, "alerts_with": int((k & flag[1]).sum()), "alerts_without": int((k & flag[2]).sum()),
                         "gained": int(gained.sum()), "gained_deaths": int((gained & y).sum()),
                         "lost": int(lost.sum()), "lost_deaths": int((lost & y).sum())})
    save("alerts_by_ga", {"rows": rows})
    for r in rows:
        print("  ", r)

    # Sequential recalibration: each test year recalibrated on all earlier years from 2018
    manifest, models = ev["load_frozen"]()
    y18, _, g18, p18 = ev["score"](manifest, models, 2018)
    rows = []
    for s in (1, 2):
        for yr in TEST:
            prior = (year < yr)
            x = np.concatenate([ev["logit"](p18[s]), ev["logit"](p[s][prior])])
            a, b = ev["fit_logistic"](x, np.concatenate([y18, y[prior]]))
            m = year == yr
            q = ev["expit"](a + b * ev["logit"](p[s][m]))
            for code, g in {"all": "All", **GROUPS}.items():
                k = (group[m] == code) if code != "all" else np.ones(q.size, bool)
                rows.append({"spec": s, "year": yr, "group": g, "oe": float(y[m][k].sum() / q[k].sum()),
                             "deaths": int(y[m][k].sum()), "expected": float(q[k].sum())})
    pooled = [{"spec": s, "group": g, "oe": sum(r["deaths"] for r in rows if r["spec"] == s and r["group"] == g)
               / sum(r["expected"] for r in rows if r["spec"] == s and r["group"] == g)}
              for s in (1, 2) for g in ["All", *GROUPS.values()]]
    save("sequential_recalibration", {"years": rows, "pooled": pooled})
    for r in pooled:
        print("   recal", r["spec"], r["group"], round(r["oe"], 3))


def refit(name, variables_drop=(), impute=False):
    fill = {}

    def prepare(data):
        if impute:
            for k, v in data.items():
                if k not in fill:
                    continue
                data[k] = np.where(np.isnan(v), fill[k], v) if k in ns["NUMERIC"] else np.where(v == "unk", fill[k], v)
        return data

    data, y, _, _ = ev["load"]([2016, 2017])
    if impute:  # median / most frequent value, learned in development only
        for k, v in data.items():
            if k in ns["NUMERIC"]:
                fill[k] = float(np.nanmedian(v))
            elif (v == "unk").any():
                values, counts = np.unique(v[v != "unk"], return_counts=True)
                fill[k] = values[counts.argmax()]
        data = prepare(data)
    original = ev["variables"]
    ev["variables"] = lambda spec: [v for v in original(spec) if v not in variables_drop]
    models = {s: ev["train"](s, data, y) for s in (1, 2)}
    ev["variables"] = original
    del data
    data, y, year, _ = ev["load"]([2018])
    data = prepare(data)
    cal, th = {}, {}
    for s in (1, 2):
        raw = ev["predict"](*models[s], data)
        cal[s] = ev["fit_logistic"](ev["logit"](raw), y)
        th[s] = ev["thresholds_from"](y, year, ev["expit"](cal[s][0] + cal[s][1] * ev["logit"](raw)))
    parts = []
    for yr in TEST:
        data, y, year, group = ev["load"]([yr])
        data = prepare(data)
        p = {s: ev["expit"](cal[s][0] + cal[s][1] * ev["logit"](ev["predict"](*models[s], data))) for s in (1, 2)}
        parts.append((y, year, group, p))
    y, year, group = (np.concatenate([q[k] for q in parts]) for k in range(3))
    p = {s: np.concatenate([q[3][s] for q in parts]) for s in (1, 2)}
    np.savez_compressed(MODELS / f"test_predictions_{name}.npz", p1=p[1], p2=p[2], death=y, year=year, group=group)
    save(name, ev["evaluate"](y, year, group, p, th))


def all_births():
    """All live births to US residents: the gestational age restriction is removed from both loaders."""
    for file, space, start, end in (("06_train_development.py", ns, "def load(year, sample):", "class Encoder:"),
                                    ("14_final_evaluation.py", ev, "def load(years):", "def logit(p):")):
        code = (ROOT / "src" / file).read_text()
        code = code[code.index(start):code.index(end)]
        old = {"06_train_development.py": "& ga.is_between(22, 47))",
               "14_final_evaluation.py": '& pl.col("OEGEST_COMB").cast(pl.Int32, strict=False).is_between(22, 47))'}[file]
        assert code.count(old) == 1
        exec(code.replace(old, ")"), space)
    refit("all_births")


if sys.argv[1] == "reuse":
    reuse()
elif sys.argv[1] == "all_births":
    all_births()
else:
    refit("no_apgar", variables_drop=("APGAR5",))
    refit("imputed", impute=True)
