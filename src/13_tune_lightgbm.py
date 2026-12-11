"""Small hyperparameter search, with configurations fixed before running, for LightGBM (fit 2016, validate 2017). 2018-2023 are never read.

  13_tune_lightgbm.py draw   writes the 40 configurations (commit before running)
  13_tune_lightgbm.py run    fits each configuration in both specifications
One configuration for both specifications, chosen by the mean AUC-PR, with calibration slope and observed/expected
within 0.9-1.1 in both. The current configuration is kept unless the gain is at least 0.005.
"""
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
(ROOT / "outputs").mkdir(exist_ok=True)
GRID_FILE = ROOT / "outputs" / "tuning_grid.json"
CURRENT = {"num_leaves": 31, "min_child_samples": 500, "learning_rate": 0.02, "n_estimators": 600,
           "colsample_bytree": 1.0, "reg_lambda": 5.0}
SPACE = {"num_leaves": [15, 31, 63, 127], "min_child_samples": [100, 500, 2000], "learning_rate": [0.02, 0.05],
         "n_estimators": [600, 1500, 3000], "colsample_bytree": [0.6, 0.8, 1.0], "reg_lambda": [0.0, 5.0, 20.0]}


def draw():
    all_ = [dict(zip(SPACE, v)) for v in itertools.product(*SPACE.values())]
    rng = np.random.default_rng(20261210)
    pick = [all_[i] for i in rng.choice(len(all_), size=40, replace=False)]
    GRID_FILE.write_text(json.dumps([CURRENT] + [c for c in pick if c != CURRENT], indent=1))
    print("configurations written:", len(json.loads(GRID_FILE.read_text())))


def run():
    from lightgbm import LGBMClassifier
    ns = {"__file__": str(ROOT / "src" / "06_train_development.py")}
    exec((ROOT / "src" / "06_train_development.py").read_text().split('if __name__ == "__main__":')[0], ns)
    kept = json.loads((ROOT / "outputs" / "selection.json").read_text())["chosen"]["kept"]
    train, y = ns["load"](2016, 0)
    valid, yv = ns["load"](2017, 0)
    matrices = {}
    for spec in (1, 2):
        variables = kept + ns["FORCED"] + (ns["RACE"] if spec == 1 else [])
        enc = ns["Encoder"](train, variables, False)
        matrices[spec] = (enc.transform(train)[0], enc.transform(valid)[0])
    del train, valid
    results = []
    out = ROOT / "outputs" / "tuning_results.json"
    for k, cfg in enumerate(json.loads(GRID_FILE.read_text())):
        t = time.time()
        row = {"config": cfg, "index": k}
        for spec, (X, V) in matrices.items():
            m = LGBMClassifier(**cfg, subsample=1.0, n_jobs=-1, verbose=-1, random_state=ns["SEED"]).fit(X, y)
            r = ns["metrics"](yv, m.predict_proba(V)[:, 1])
            row[f"spec{spec}"] = {key: float(r[key]) for key in ("auc_pr", "calibration_slope", "observed_over_expected",
                                                                 "sensitivity_top1pct")}
        row["mean_auc_pr"] = (row["spec1"]["auc_pr"] + row["spec2"]["auc_pr"]) / 2
        row["eligible"] = all(0.9 <= row[f"spec{s}"][key] <= 1.1 for s in (1, 2)
                              for key in ("calibration_slope", "observed_over_expected"))
        results.append(row)
        eligible = [r for r in results if r["eligible"]]
        best = max(eligible, key=lambda r: r["mean_auc_pr"]) if eligible else None
        current = results[0]
        adopt = best is not None and best["mean_auc_pr"] - current["mean_auc_pr"] >= 0.005
        out.write_text(json.dumps({"current": current, "best": best, "adopted": (best if adopt else current)["config"],
                                   "changed": adopt, "all": results}, indent=1))
        print(k, round(row["mean_auc_pr"], 5), row["eligible"], cfg, f"{time.time() - t:.0f}s", flush=True)


draw() if sys.argv[1] == "draw" else run()
