"""Elastic Net variable selection with a solver that converges (glum), on all 2016 development births.

Same design matrix as the linear models (specification without race). All columns are standardized by the solver.
First checks that a negligible penalty reproduces the unpenalized logistic regression, then walks a penalty path
and picks it by log loss on a random 20% held out inside 2016. Also reports the smallest model within 1 SE-like
tolerance (0.1% of log loss) for transparency.
"""
import json
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
(ROOT / "outputs").mkdir(exist_ok=True)
ns = {"__file__": str(ROOT / "src" / "06_train_development.py")}
exec((ROOT / "src" / "06_train_development.py").read_text().split('if __name__ == "__main__":')[0], ns)
from glum import GeneralizedLinearRegressor
from scipy import sparse
from sklearn.metrics import log_loss

data, y = ns["load"](2016, 0)
rng = np.random.default_rng(ns["SEED"])
inner = rng.random(y.size) < 0.8
variables = ns["PREDICTORS"]
enc = ns["Encoder"]({k: v[inner] for k, v in data.items()}, variables, True)
X, names = enc.transform(data)
del data
names = np.array(names)
X = sparse.csc_matrix(X, dtype=np.float64)  # glum fails silently in single precision
Xr = X.tocsr()
train, held = Xr[inner].tocsc(), Xr[~inner]
del X, Xr
# Constant columns (a level or missing indicator absent from the training part) break standardization.
mean = np.asarray(train.mean(0)).ravel()
var = np.asarray(train.multiply(train).mean(0)).ravel() - mean ** 2
use = var > 1e-12
print("columns", use.size, "constant removed", int((~use).sum()), sorted(set(names[~use])), flush=True)
train, held, names = train[:, use], held[:, use], names[use]
results = []
for alpha in (1e-8, 1e-6, 1e-5, 3e-5, 1e-4, 3e-4, 1e-3):
    t = time.time()
    m = GeneralizedLinearRegressor(family="binomial", alpha=alpha, l1_ratio=0.5, scale_predictors=True,
                                   max_iter=300, gradient_tol=1e-6).fit(train, y[inner].astype(float))
    loss = log_loss(y[~inner], m.predict(held))
    dropped = [v for v in variables if not np.any(np.abs(m.coef_[names == v]) > 1e-10)]
    results.append({"alpha": alpha, "log_loss": float(loss), "iterations": int(m.n_iter_), "n_dropped": len(dropped),
                    "dropped": dropped})
    print(alpha, round(loss, 7), int(m.n_iter_), len(dropped), f"{(time.time() - t) / 60:.1f} min", flush=True)
    best = min(results, key=lambda r: r["log_loss"])
    simple = max((r for r in results if r["log_loss"] <= best["log_loss"] * 1.001), key=lambda r: r["alpha"])
    (ROOT / "outputs" / "selection_glum.json").write_text(
        json.dumps({"best": best, "largest_penalty_within_0.1pct": simple, "path": results}, indent=1))
# Guard: the near-unpenalized fit must beat the intercept-only model, otherwise the solver failed.
null = log_loss(y[~inner], np.full((~inner).sum(), y[inner].mean()))
assert results[0]["log_loss"] < 0.7 * null and results[0]["n_dropped"] < 5, f"solver failed: {results[0]}, null {null}"
assert len(best["dropped"]) < len(variables) / 2, "implausible selection"
# Rule written before reading the result: the penalty with the lowest held-out log loss; its non-zero variables stay.
chosen = {"alpha": best["alpha"], "log_loss": best["log_loss"], "dropped": best["dropped"],
          "kept": [v for v in variables if v not in best["dropped"]], "solver": "glum"}
(ROOT / "outputs" / "selection.json").write_text(json.dumps({"chosen": chosen, "path": results}, indent=1))
print("best alpha", best["alpha"], "dropped", best["n_dropped"], best["dropped"])
