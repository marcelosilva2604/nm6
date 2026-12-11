"""Final model, calibration, rehearsal and one-time test (study protocol).

  14_final_evaluation.py levels    category levels in 2018-2023 versus development (no outcome read)
  14_final_evaluation.py rehearse  full evaluation code on 2017, models fitted on 2016
  14_final_evaluation.py freeze    refit on 2016-2017, calibrate on 2018, save models, thresholds, manifest
  14_final_evaluation.py test      2019-2023, once; needs the empty file outputs/UNLOCK_TEST

Specification 1 = with race and Hispanic origin, 2 = without. Contrast = specification 2 minus specification 1.
"""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[1]
(ROOT / "outputs").mkdir(exist_ok=True)
ns = {"__file__": str(ROOT / "src" / "06_train_development.py")}
exec((ROOT / "src" / "06_train_development.py").read_text().split('if __name__ == "__main__":')[0], ns)
OUT, MODELS, SEED = ROOT / "outputs", ROOT / "data" / "frozen", ns["SEED"]
GROUPS = {"1": "NH White", "2": "NH Black", "7": "Hispanic", "4": "NH Asian"}  # MRACEHISP, maternal
OTHER = {"3": "NH AIAN", "5": "NH NHOPI", "6": "NH multiracial", "8": "Origin unknown"}
CAPACITIES, REPLICATES, MARGIN = (0.01, 0.05, 0.10), 10_000, 0.02


def params():
    f = OUT / "tuning_results.json"
    assert f.exists(), "run the hyperparameter search first"
    return json.loads(f.read_text())["adopted"]


def variables(spec):
    kept = json.loads((OUT / "selection.json").read_text())["chosen"]["kept"]
    assert len(kept) == 54, "unexpected selection list"
    return kept + ns["FORCED"] + (ns["RACE"] if spec == 1 else [])


def load(years):
    """Predictors, outcome, year and maternal group, in the same record order."""
    data, y, year, group = [], [], [], []
    for yr in years:
        d, death = ns["load"](yr, 0)
        extra = (pl.scan_parquet(ROOT / "data" / "births" / f"births_{yr}.parquet")
                 .filter((pl.col("RESTATUS") != "4") & pl.col("OEGEST_COMB").cast(pl.Int32, strict=False).is_between(22, 47))
                 .select("MRACEHISP").collect())
        assert extra.height == death.size
        data.append(d)
        y.append(death)
        year.append(np.full(death.size, yr))
        group.append(extra["MRACEHISP"].to_numpy().astype("U1"))
    data = {k: np.concatenate([d[k] for d in data]) for k in data[0]}
    return data, np.concatenate(y), np.concatenate(year), np.concatenate(group)


def logit(p):
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-12, 1 - 1e-12)
    return np.log(p / (1 - p))


def expit(z):
    return 1 / (1 + np.exp(-z))


def fit_logistic(x, y):
    """Intercept and slope of y on x (unpenalized)."""
    from sklearn.linear_model import LogisticRegression
    m = LogisticRegression(C=np.inf, solver="lbfgs", max_iter=2000, tol=1e-8).fit(x.reshape(-1, 1), y)
    return float(m.intercept_[0]), float(m.coef_[0][0])


def offset_intercept(offset, y):
    """Calibration-in-the-large: intercept with the slope fixed at 1."""
    a = 0.0
    for _ in range(50):
        p = expit(offset + a)
        step = (y.sum() - p.sum()) / (p * (1 - p)).sum()
        a += step
        if abs(step) < 1e-10:
            break
    return float(a)


def train(spec, data, y):
    from lightgbm import LGBMClassifier
    enc = ns["Encoder"](data, variables(spec), False)
    X, _ = enc.transform(data)
    m = LGBMClassifier(**params(), subsample=1.0, n_jobs=-1, verbose=-1, random_state=SEED).fit(X, y)
    return enc, m.booster_


def predict(enc, booster, data):
    return booster.predict(enc.transform(data)[0])


def order_of(p, year):
    """Records of each year sorted by risk; ties broken by a seeded priority that ignores outcome and specification."""
    out = {}
    for yr in np.unique(year):
        idx = np.flatnonzero(year == yr)
        priority = np.random.default_rng([SEED, int(yr)]).random(idx.size)
        out[int(yr)] = idx[np.lexsort((priority, -p[idx]))]
    return out


def flags(order, n, capacity):
    f = np.zeros(n, dtype=bool)
    for idx in order.values():
        f[idx[: int(np.floor(capacity * idx.size + 0.5))]] = True
    return f


def bootstrap_sensitivity(orders, y, group, year, capacity=0.01):
    """Paired Poisson bootstrap within year. Only the top 3k of each ranking and the deaths can change a result."""
    rng = np.random.default_rng(SEED)
    parts = []
    for yr in np.unique(year):
        n = int((year == yr).sum())
        k = int(np.floor(capacity * n + 0.5))
        tops = {s: orders[s][int(yr)][: 3 * k] for s in (1, 2)}
        union = np.unique(np.concatenate([tops[1], tops[2], np.flatnonzero((year == yr) & y)]))
        pos = {s: np.searchsorted(union, tops[s]) for s in (1, 2)}
        dead = np.flatnonzero(y[union])
        parts.append((k, union.size, pos, dead, group[union][dead]))
    codes = list(GROUPS)
    sens = {s: np.empty((REPLICATES, len(codes))) for s in (1, 2)}
    for b in range(REPLICATES):
        caught = {s: np.zeros(len(codes)) for s in (1, 2)}
        total = np.zeros(len(codes))
        for k, size, pos, dead, dgroup in parts:
            w = rng.poisson(1.0, size).astype(np.float64)
            for j, c in enumerate(codes):
                total[j] += w[dead][dgroup == c].sum()
            for s in (1, 2):
                ww = w[pos[s]]
                before = np.cumsum(ww) - ww
                assert before[-1] + ww[-1] >= k, "top 3k too short"
                taken = np.zeros(size)
                taken[pos[s]] = np.clip(k - before, 0, ww)
                for j, c in enumerate(codes):
                    caught[s][j] += taken[dead][dgroup == c].sum()
        for s in (1, 2):
            sens[s][b] = caught[s] / total
    return sens


def oe_difference_ci(y, p1, p2, mask):
    """CI of |ln(O/E)| without race minus with race; sums over millions of births are drawn as multivariate normal."""
    m = np.column_stack([y[mask].astype(float), p1[mask], p2[mask]])
    draws = np.random.default_rng(SEED).multivariate_normal(m.sum(0), m.T @ m, REPLICATES)
    d = np.abs(np.log(draws[:, 0] / draws[:, 2])) - np.abs(np.log(draws[:, 0] / draws[:, 1]))
    return [float(x) for x in np.percentile(d, [2.5, 97.5])]


def evaluate(y, year, group, p, thresholds):
    from sklearn.metrics import average_precision_score, roc_auc_score
    orders = {s: order_of(p[s], year) for s in (1, 2)}
    names = {**GROUPS, **OTHER}
    strata = {"All": np.ones(y.size, bool)} | {names[c]: group == c for c in names}
    res = {"n": int(y.size), "deaths": int(y.sum()), "cells": [], "primary": {}, "calibration_difference": {}}
    flag = {(s, c): flags(orders[s], y.size, c) for s in (1, 2) for c in CAPACITIES}
    for s in (1, 2):
        flag[(s, "threshold_2018")] = p[s] >= thresholds[s]["capacity_1pct"]
        flag[(s, "youden_2018")] = p[s] >= thresholds[s]["youden"]
    for label, mask in strata.items():
        for yr in [None] + [int(v) for v in np.unique(year)]:
            m = mask if yr is None else mask & (year == yr)
            if not y[m].sum() or y[m].all():
                continue
            for s in (1, 2):
                z = logit(p[s][m])
                cell = {"group": label, "year": yr or "all", "spec": s, "births": int(m.sum()), "deaths": int(y[m].sum()),
                        "oe": float(y[m].sum() / p[s][m].sum()), "intercept_offset": offset_intercept(z, y[m]),
                        "slope": fit_logistic(z, y[m])[1], "auc_pr": float(average_precision_score(y[m], p[s][m])),
                        "auroc": float(roc_auc_score(y[m], p[s][m]))}
                for key in CAPACITIES + ("threshold_2018", "youden_2018"):
                    f = flag[(s, key)][m]
                    tp, fp = int((f & y[m]).sum()), int((f & ~y[m]).sum())
                    cell[str(key)] = {"sensitivity": tp / int(y[m].sum()), "ppv": tp / max(tp + fp, 1),
                                      "false_positives": fp, "alerts_per_1000": 1000 * (tp + fp) / int(m.sum())}
                if yr is None:  # calibration curve by tenths of predicted risk among the alerts and overall
                    edges = np.quantile(p[s][m], [0, .5, .9, .99, .999, 1])
                    bin_ = np.clip(np.searchsorted(edges, p[s][m], side="right") - 1, 0, 4)
                    cell["curve"] = [[float(p[s][m][bin_ == i].mean()), float(y[m][bin_ == i].mean()), int((bin_ == i).sum())]
                                     for i in range(5) if (bin_ == i).any()]
                res["cells"].append(cell)
        if y[mask].sum():
            res["calibration_difference"][label] = oe_difference_ci(y, p[1], p[2], mask)
    for key in CAPACITIES:
        a, b = flag[(1, key)], flag[(2, key)]
        res[f"reclassification_{key}"] = {
            label: {"deaths_gained_without_race": int((b & ~a & y & m).sum()), "deaths_lost_without_race": int((a & ~b & y & m).sum()),
                    "alerts_gained": int((b & ~a & m).sum()), "alerts_lost": int((a & ~b & m).sum())}
            for label, m in strata.items()}
    sens = bootstrap_sensitivity(orders, y, group, year)
    for j, c in enumerate(GROUPS):
        m = (group == c) & y
        point = [float(flag[(s, 0.01)][m].mean()) for s in (1, 2)]
        delta = sens[2][:, j] - sens[1][:, j]
        lo, hi = (float(x) for x in np.percentile(delta, [0.625, 99.375]))
        if -MARGIN <= lo and hi <= MARGIN:
            verdict = "no relevant difference"
        elif lo > MARGIN or hi < -MARGIN:
            verdict = "relevant difference"
        else:
            verdict = "inconclusive"
        res["primary"][GROUPS[c]] = {"deaths": int(m.sum()), "sensitivity_with_race": point[0],
                                     "sensitivity_without_race": point[1], "difference": point[1] - point[0],
                                     "ci98.75": [lo, hi], "verdict": verdict}
    return res


def thresholds_from(y, year, p):
    from sklearn.metrics import roc_curve
    order = order_of(p, year)
    k = {yr: int(np.floor(0.01 * idx.size + 0.5)) for yr, idx in order.items()}
    cut = float(min(p[idx[k[yr] - 1]] for yr, idx in order.items()))
    fpr, tpr, thr = roc_curve(y, p)
    j = tpr - fpr
    return {"capacity_1pct": cut, "youden": float(thr[j == j.max()].max())}


def levels():
    cats = [v for v in variables(1) if v not in ns["NUMERIC"] and v != "PATERNAL_MISSING"]
    seen = {v: set() for v in cats}
    report = {}
    for yr in range(2016, 2024):
        d, _ = ns["load"](yr, 0)  # the outcome returned here is discarded without being read
        for v in cats:
            values = set(np.unique(d[v]).tolist())
            if yr <= 2017:
                seen[v] |= values
            elif values - seen[v]:
                report.setdefault(str(yr), {})[v] = sorted(values - seen[v])
    (OUT / "level_audit.json").write_text(json.dumps(report, indent=1))
    print("levels unseen in development:", report or "none")


def rehearse():
    data, y, year, group = load([2016])
    models = {s: train(s, data, y) for s in (1, 2)}
    del data
    data, y, year, group = load([2017])
    p = {s: predict(*models[s], data) for s in (1, 2)}
    th = {s: thresholds_from(y, year, p[s]) for s in (1, 2)}
    res = evaluate(y, year, group, p, th)
    (OUT / "rehearsal_2017.json").write_text(json.dumps(res, indent=1))
    for g, r in res["primary"].items():
        width = r["ci98.75"][1] - r["ci98.75"][0]
        print(f"{g}: deaths {r['deaths']}, interval width {100 * width:.2f} points in one year, "
              f"about {100 * width / np.sqrt(5):.2f} points expected over five years")


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def freeze():
    MODELS.mkdir(parents=True, exist_ok=True)
    data, y, _, _ = load([2016, 2017])
    models = {s: train(s, data, y) for s in (1, 2)}
    del data
    data, y, year, _ = load([2018])
    manifest = {"params": params(), "specifications": {}}
    for s, (enc, booster) in models.items():
        raw = predict(enc, booster, data)
        a, b = fit_logistic(logit(raw), y)
        assert b > 0, "recalibration would reverse the ranking"
        th = thresholds_from(y, year, expit(a + b * logit(raw)))
        booster.save_model(str(MODELS / f"lightgbm_spec{s}.txt"))
        (MODELS / f"levels_spec{s}.json").write_text(json.dumps(
            {"variables": enc.variables, "levels": {k: v.tolist() for k, v in enc.levels.items()}}))
        manifest["specifications"][str(s)] = {"intercept": a, "slope": b, "thresholds": th,
                                              "model_sha256": sha(MODELS / f"lightgbm_spec{s}.txt"),
                                              "levels_sha256": sha(MODELS / f"levels_spec{s}.json")}
    manifest["births_sha256"] = {str(yr): sha(ROOT / "data" / "births" / f"births_{yr}.parquet") for yr in range(2016, 2024)}
    manifest["versions"] = {m: __import__(m).__version__ for m in ("numpy", "polars", "sklearn", "lightgbm")}
    (OUT / "frozen_manifest.json").write_text(json.dumps(manifest, indent=1))
    print("frozen", json.dumps(manifest["specifications"], indent=1))


def load_frozen():
    import lightgbm
    manifest = json.loads((OUT / "frozen_manifest.json").read_text())
    models = {}
    for s in (1, 2):
        spec = json.loads((MODELS / f"levels_spec{s}.json").read_text())
        for name, key in ((f"lightgbm_spec{s}.txt", "model_sha256"), (f"levels_spec{s}.json", "levels_sha256")):
            assert sha(MODELS / name) == manifest["specifications"][str(s)][key], name
        enc = ns["Encoder"].__new__(ns["Encoder"])
        enc.variables, enc.linear, enc.num, enc.cuts = spec["variables"], False, {}, {}
        enc.levels = {k: np.array(v) for k, v in spec["levels"].items()}
        models[s] = (enc, lightgbm.Booster(model_file=str(MODELS / f"lightgbm_spec{s}.txt")))
    return manifest, models


def score(manifest, models, yr):
    data, y, year, group = load([yr])
    p = {}
    for s in (1, 2):
        m = manifest["specifications"][str(s)]
        p[s] = expit(m["intercept"] + m["slope"] * logit(predict(*models[s], data)))
    return y, year, group, p


def check():
    """The reloaded models must reproduce the 2018 thresholds recorded at freezing."""
    manifest, models = load_frozen()
    y, year, _, p = score(manifest, models, 2018)
    for s in (1, 2):
        got, ref = thresholds_from(y, year, p[s]), manifest["specifications"][str(s)]["thresholds"]
        print(s, got, ref)
        assert all(np.isclose(got[k], ref[k], rtol=1e-9) for k in ref)
    print("reloaded models reproduce the frozen thresholds")


def test():
    assert (OUT / "UNLOCK_TEST").exists(), "the test set is locked: create the empty file outputs/UNLOCK_TEST to run it once"
    assert not (OUT / "test_results.json").exists(), "the test was already run"
    dirty = subprocess.run(["git", "status", "--porcelain", "src", "outputs/frozen_manifest.json"], cwd=ROOT,
                           capture_output=True, text=True).stdout.strip()
    assert not dirty, f"code or manifest not committed:\n{dirty}"
    manifest, models = load_frozen()
    for yr in range(2019, 2024):
        assert sha(ROOT / "data" / "births" / f"births_{yr}.parquet") == manifest["births_sha256"][str(yr)]
    parts = [score(manifest, models, yr) for yr in range(2019, 2024)]  # one year at a time (memory)
    y, year, group = (np.concatenate([q[k] for q in parts]) for k in range(3))
    p = {s: np.concatenate([q[3][s] for q in parts]) for s in (1, 2)}
    th = {s: manifest["specifications"][str(s)]["thresholds"] for s in (1, 2)}
    res = evaluate(y, year, group, p, th)
    (OUT / "test_results.json").write_text(json.dumps(res, indent=1))
    np.savez_compressed(MODELS / "test_predictions.npz", p1=p[1], p2=p[2], death=y, year=year, group=group)
    print(json.dumps(res["primary"], indent=1))


{"levels": levels, "rehearse": rehearse, "freeze": freeze, "check": check, "test": test}[sys.argv[1]]()
