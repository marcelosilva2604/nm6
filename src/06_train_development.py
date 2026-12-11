"""Development stage (study protocol): fit on 2016, validate on 2017. The 2019-2023 test is never read here.

Specification 1 = with maternal and paternal race and Hispanic origin; specification 2 = without that block.
Variable selection (Elastic Net) is done once, on specification 2, and the race block is added to specification 1.
All algorithms receive categorical variables as 0/1 columns. Numerics: linear family gets median imputation +
missing indicator, robust scaling (standard deviation when the IQR is zero) and splines for four variables;
tree family gets the raw value with -1 for missing.
This first pass uses fixed hyperparameters (tuning is a later step).

Usage: 06_train_development.py select | fit <algorithm> <spec> | run   [--sample N]
"""
import argparse
import csv
import json
import os
import resource
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[1]
(ROOT / "outputs").mkdir(exist_ok=True)
ns = {"__file__": str(ROOT / "src" / "03_validity_development.py")}
exec((ROOT / "src" / "03_validity_development.py").read_text().split("d = pl.concat(")[0], ns)
RULES, is_valid, NOT_APPLICABLE = ns["RULES"], ns["is_valid"], ns["NOT_APPLICABLE"]
CAND = [(n, role) for n, role, _ in ns["CAND"] if role in ("predictor", "race_block")]
PREDICTORS = [n for n, r in CAND if r == "predictor"]
FORCED = ["PATERNAL_MISSING"]  # in both specifications: a social marker, not race (study protocol)
NOAPGAR = os.environ.get("NOAPGAR") == "1"  # model without the 5-minute Apgar score
SUFFIX = "_noapgar" if NOAPGAR else ""
RACE = [n for n, r in CAND if r == "race_block"]
NUMERIC = ("MAGER FAGECOMB PRIORLIVE PRIORDEAD PRIORTERM PREVIS PRECARE BMI PWGT_R DWGT_R WTGAIN "
           "CIG_0 CIG_1 CIG_2 CIG_3 OEGEST_COMB BRTHWGT APGAR5").split()
SPLINED = ["OEGEST_COMB", "BRTHWGT", "MAGER", "PREVIS", "APGAR5"]
HISPANIC_DETAIL = ["MHISP_R", "FHISP_R"]  # aggregated to yes / no / unknown
LINEAR = ["logistic", "elastic_net", "linear_svm", "naive_bayes", "mlp"]
ALGOS = ["logistic", "linear_svm", "naive_bayes", "decision_tree", "random_forest",
         "xgboost", "lightgbm", "catboost", "mlp"]
TRAIN_YEAR, VALID_YEAR, SEED = 2016, 2017, 20261210


def load(year, sample):
    ga = pl.col("OEGEST_COMB").cast(pl.Int32, strict=False)
    age = pl.col("AGEDX").cast(pl.Int32, strict=False)
    d = (pl.scan_parquet(ROOT / "data" / "births" / f"births_{year}.parquet")
         .filter((pl.col("RESTATUS") != "4") & ga.is_between(22, 47))
         .select([pl.col(n) for n, _ in CAND] + [pl.col("BWTIMP"),
                 (pl.col("matched") & (age <= 27)).fill_null(False).alias("death")])
         .collect())
    if sample:
        d = d.sample(sample, seed=SEED)
    out = {}
    for n, _ in CAND:
        spec = RULES[n] + ("," + NOT_APPLICABLE[n] if n in NOT_APPLICABLE else "")
        valid = d.select(is_valid(n, RULES[n])).to_series()
        if n == "BRTHWGT":
            valid = valid & (d["BWTIMP"] != "1")
        if n in NUMERIC:
            x = d[n].cast(pl.Float32, strict=False).to_numpy().copy()
            x[~valid.to_numpy()] = np.nan
            out[n] = x
        else:
            c = d[n].to_numpy().astype("U8")
            c[~valid.to_numpy()] = "unk"
            if n in HISPANIC_DETAIL:
                c = np.where(c == "unk", "unk", np.where(c == "0", "no", "yes"))
            out[n] = c
    # Previous cesareans: values above those seen in development appear in later years; group as "10 or more".
    if "RF_CESARN" in out:
        c = out["RF_CESARN"]
        high = np.array([x.isdigit() and int(x) >= 10 for x in c])
        out["RF_CESARN"] = np.where(high, "10", c)
    # Plurality: the top category changed meaning in 2018 (4 = quadruplet or higher).
    out["DPLURAL"] = np.where(out["DPLURAL"] == "5", "4", out["DPLURAL"])
    # Birth order within the set: "9" is not applicable for singletons and unknown for multiples.
    order, plur = out["SETORDER_R"], out["DPLURAL"]
    out["SETORDER_R"] = np.where((order == "9") & (plur != "1"), "unk", order)
    out["PATERNAL_MISSING"] = np.where((~d.select(is_valid("FAGECOMB", RULES["FAGECOMB"])).to_series().to_numpy())
                                       & (~d.select(is_valid("FEDUC", RULES["FEDUC"])).to_series().to_numpy()), "yes", "no")
    return out, d["death"].to_numpy()


class Encoder:
    """Everything learned here (levels, medians, scales, knots) comes from the training data only."""

    def __init__(self, data, variables, linear, binned=False):
        from sklearn.preprocessing import SplineTransformer
        self.variables, self.linear, self.levels, self.num = variables, linear, {}, {}
        self.cuts = {}  # binned=True (Naive Bayes): numerics become 0/1 bands learned on training data
        for v in variables:
            x = data[v]
            if v not in NUMERIC:
                self.levels[v] = np.unique(x)
                continue
            if binned:
                self.cuts[v] = np.unique(np.percentile(x[~np.isnan(x)], [0.5, 2, 10, 25, 50, 75, 90, 99.5]))
                continue
            if not linear:
                continue
            ok = x[~np.isnan(x)]
            q1, med, q3 = np.percentile(ok, [25, 50, 75])
            scale = (q3 - q1) or ok.std() or 1.0
            spline = None
            if v in SPLINED:
                # Boundary knots at the observed minimum and maximum: the high-risk tail must not be flattened.
                knots = np.unique(np.percentile(ok, [0, 0.5, 2, 10, 50, 90, 100]))
                z = ((knots - med) / scale).reshape(-1, 1)
                spline = SplineTransformer(degree=3, knots=z, include_bias=False, extrapolation="constant").fit(z)
            self.num[v] = (med, scale, spline)

    def transform(self, data):
        n = len(data[self.variables[0]])
        names, cols = [], []
        for v in self.variables:
            x = data[v]
            if v in self.levels:
                for lv in self.levels[v]:
                    names.append(v)
                    cols.append((x == lv, None))
            elif v in self.cuts:
                band = np.where(np.isnan(x), -1, np.searchsorted(self.cuts[v], x, side="right"))
                for b in range(-1, len(self.cuts[v]) + 1):
                    names.append(v)
                    cols.append((band == b, None))
            elif not self.linear:
                names.append(v)
                cols.append((None, np.where(np.isnan(x), -1.0, x)))
            else:
                med, scale, spline = self.num[v]
                miss = np.isnan(x)
                z = ((np.where(miss, med, x) - med) / scale).astype(np.float32)
                if spline is None:
                    names.append(v)
                    cols.append((None, z))
                else:
                    b = spline.transform(z.reshape(-1, 1))
                    for j in range(b.shape[1]):
                        names.append(v)
                        cols.append((None, b[:, j]))
                names.append(v)
                cols.append((miss, None))
        out = np.empty((n, len(cols)), dtype=np.float32, order="F")
        for j, (flag, val) in enumerate(cols):
            out[:, j] = flag if val is None else val
        return out, names


def select(sample):
    raise SystemExit("Variable selection is done by src/12_selection_glum.py (the saga version did not converge).")


def model(algo):
    if algo == "logistic":  # classical maximum likelihood, no penalty: the epidemiological reference
        from sklearn.linear_model import LogisticRegression
        return LogisticRegression(C=np.inf, solver="lbfgs", max_iter=3000, tol=1e-6)
    if algo == "elastic_net":
        from sklearn.linear_model import LogisticRegression
        return LogisticRegression(l1_ratio=0.5, C=1.0, solver="saga", max_iter=1000, tol=1e-4)
    if algo == "linear_svm":
        from sklearn.svm import LinearSVC
        return LinearSVC(C=0.1, dual=False, max_iter=2000)
    if algo == "naive_bayes":
        from sklearn.naive_bayes import BernoulliNB
        return BernoulliNB(alpha=1.0)
    if algo == "decision_tree":
        from sklearn.tree import DecisionTreeClassifier
        return DecisionTreeClassifier(max_depth=12, min_samples_leaf=200, random_state=SEED)
    if algo == "random_forest":
        from sklearn.ensemble import RandomForestClassifier
        return RandomForestClassifier(n_estimators=300, min_samples_leaf=100, max_samples=0.5, n_jobs=-1,
                                      random_state=SEED)
    if algo == "xgboost":
        from xgboost import XGBClassifier
        return XGBClassifier(n_estimators=600, learning_rate=0.03, max_depth=6, min_child_weight=5,
                             tree_method="hist", n_jobs=-1, random_state=SEED)
    if algo == "lightgbm":
        from lightgbm import LGBMClassifier
        return LGBMClassifier(n_estimators=600, learning_rate=0.02, num_leaves=31, min_child_samples=500,
                              reg_lambda=5.0, n_jobs=-1, verbose=-1, random_state=SEED)
    if algo == "catboost":
        from catboost import CatBoostClassifier
        return CatBoostClassifier(iterations=800, learning_rate=0.05, depth=6, verbose=0, random_seed=SEED,
                                  allow_writing_files=False)
    from sklearn.neural_network import MLPClassifier
    # No early stopping: sklearn monitors accuracy, which does not move with a rare outcome.
    return MLPClassifier(hidden_layer_sizes=(64, 32), alpha=1e-4, batch_size=4096, max_iter=30,
                         learning_rate_init=1e-3, early_stopping=False, tol=0.0, n_iter_no_change=1000,
                         random_state=SEED)


def metrics(y, p):
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-9, 1 - 1e-9)  # float32 would round 1 - 1e-9 to 1
    logit = np.log(p / (1 - p)).reshape(-1, 1)
    cal = LogisticRegression(C=np.inf, max_iter=1000).fit(logit, y)
    # Ties at the cut are broken at random (fixed seed), never by file order.
    jitter = np.random.default_rng(SEED).random(y.size)
    top = np.lexsort((jitter, -p))[: int(round(0.01 * y.size))]
    return {"auc_pr": average_precision_score(y, p), "auc_roc": roc_auc_score(y, p), "brier": brier_score_loss(y, p),
            "observed_over_expected": y.sum() / p.sum(), "calibration_slope": float(cal.coef_[0][0]),
            "calibration_intercept": float(cal.intercept_[0]), "sensitivity_top1pct": y[top].sum() / y.sum(), "n_at_p_over_half": int((p > 0.5).sum()),
            "ppv_top1pct": y[top].mean()}


def fit(algo, spec, sample):
    from scipy import sparse
    sel = json.loads((ROOT / "outputs" / f"selection{'_sample' if sample else ''}.json").read_text())["chosen"]
    variables = [v for v in sel["kept"] if not (NOAPGAR and v == "APGAR5")] + FORCED + (RACE if spec == 1 else [])
    data, y = load(TRAIN_YEAR, sample)
    enc = Encoder(data, variables, algo in LINEAR, binned=algo == "naive_bayes")
    X, _ = enc.transform(data)
    del data
    if algo in ("logistic", "elastic_net", "linear_svm"):
        X = sparse.csr_matrix(X)
    m = model(algo)
    t = time.time()
    m.fit(X, y)
    fit_s = time.time() - t
    platt = None
    if algo == "linear_svm":  # no probabilities: logistic map from the score, fitted on training data
        from sklearn.linear_model import LogisticRegression
        platt = LogisticRegression(C=np.inf, max_iter=1000).fit(m.decision_function(X).reshape(-1, 1), y)
    columns = X.shape[1]
    iterations = int(np.max(getattr(m, "n_iter_", 0)))
    del X, y
    data, y = load(VALID_YEAR, sample)
    V, _ = enc.transform(data)
    del data
    if algo in ("logistic", "elastic_net", "linear_svm"):
        V = sparse.csr_matrix(V)
    if platt is not None:
        p = platt.predict_proba(m.decision_function(V).reshape(-1, 1))[:, 1]
    else:
        if algo == "naive_bayes":  # work in log space to avoid 0/0 in predict_proba
            from scipy.special import expit
            j = m.predict_joint_log_proba(V)
            p = expit(j[:, 1] - j[:, 0])
        else:
            p = m.predict_proba(V)[:, 1]
    assert np.isfinite(p).all(), "non-finite probabilities"
    folder = ROOT / "data" / ("dev_predictions_sample" if sample else "dev_predictions" + SUFFIX)
    folder.mkdir(parents=True, exist_ok=True)
    np.save(folder / f"{algo}_spec{spec}.npy", p.astype(np.float32))
    print(json.dumps({"algorithm": algo, "spec": spec, "variables": len(variables), "columns": int(columns), "iterations": iterations,
                      **{k: float(v) for k, v in metrics(y, p).items()}, "fit_seconds": round(fit_s, 1),
                      "peak_gb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9, 1)}))


def run(sample):
    suffix = "_sample" if sample else ""
    extra = ["--sample", str(sample)] if sample else []
    out = ROOT / "outputs" / f"development_results{suffix}{SUFFIX}.csv"
    rows = []
    for algo in ALGOS:
        for spec in (2, 1):
            p = subprocess.run([sys.executable, __file__, "fit", algo, str(spec)] + extra, capture_output=True, text=True)
            row = {"algorithm": algo, "spec": spec}
            if p.returncode == 0:
                row |= json.loads(p.stdout.strip().splitlines()[-1]) | {"status": "ok"}
            else:
                row["status"] = "error: " + (p.stderr.strip().splitlines() or ["killed"])[-1][:300]
            rows.append(row)
            print(row, flush=True)
            keys = list(dict.fromkeys(k for r in rows for k in r))
            with open(out, "w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=keys)
                w.writeheader()
                w.writerows(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["select", "fit", "run"])
    ap.add_argument("algo", nargs="?")
    ap.add_argument("spec", nargs="?", type=int)
    ap.add_argument("--sample", type=int, default=0)
    a = ap.parse_args()
    if a.step == "select":
        select(a.sample)
    elif a.step == "fit":
        fit(a.algo, a.spec, a.sample)
    else:
        run(a.sample)
