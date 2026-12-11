"""Mean absolute SHAP value per predictor (frozen models), in a random sample of the 2018 calibration cohort."""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
(ROOT / "outputs").mkdir(exist_ok=True)
ev = {"__file__": str(ROOT / "src" / "14_final_evaluation.py")}
exec((ROOT / "src" / "14_final_evaluation.py").read_text().split('{"levels": levels')[0], ev)

manifest, models = ev["load_frozen"]()
data, y, _, group = ev["load"]([2018])
rng = np.random.default_rng(ev["SEED"])
idx = rng.choice(y.size, 200_000, replace=False)
sample = {k: v[idx] for k, v in data.items()}
out = {}
for s in (1, 2):
    enc, booster = models[s]
    X, names = enc.transform(sample)
    contrib = booster.predict(X, pred_contrib=True)[:, :-1]
    names = np.array(names)
    total = {v: float(np.abs(contrib[:, names == v].sum(1)).mean()) for v in enc.variables}
    out[str(s)] = dict(sorted(total.items(), key=lambda kv: -kv[1]))
    print(s, list(out[str(s)].items())[:15])
(ROOT / "outputs" / "shap_2018.json").write_text(json.dumps(out, indent=1))
