"""Unusual-pattern check: learns ONLY from normal Isaac runs, so it needs no attack examples.
python novelty.py /path/to/AI_team_data"""
import json, sys
from pathlib import Path
import joblib
import numpy as np
from sklearn.ensemble import IsolationForest
import sim


def fit(X):
    """Two views: how far any single value leaves its normal range, and an Isolation Forest."""
    lo, hi = X.quantile(.001), X.quantile(.999)
    span = (hi - lo) + X.std() + 1e-3
    return {"lo": lo, "hi": hi, "span": span,
            "forest": IsolationForest(n_estimators=200, random_state=0, n_jobs=-1).fit(X)}


def scores(b, X):
    X = X[b["lo"].index].fillna(-1)
    outside = np.maximum((b["lo"] - X) / b["span"], (X - b["hi"]) / b["span"]).clip(lower=0).max(axis=1)
    return outside.to_numpy(), -b["forest"].score_samples(X)


def flags(b, X):
    r, f = scores(b, X)
    return sim.persist((r > b["range_limit"]) | (f > b["forest_limit"]), 3)   # 1.5 s in a row


def main(root):
    runs = sim.load(root)
    cols = list(runs[0]["X"].columns)
    pick = lambda seed: [r for r in runs if r["seed"] == seed and r["folder"].lower().startswith("normal") or
                         r["seed"] == seed and (r["y"] == "none").all()]
    join = lambda rs: __import__("pandas").concat([r["X"][cols] for r in rs]).fillna(-1)
    # limits from held-out normal data: fit on seed 1, set limits on seed 2
    a, b2 = join(pick(1)), join(pick(2))
    r, f = scores(fit(a), b2)
    limits = {"range_limit": float(np.quantile(r, .995)), "forest_limit": float(np.quantile(f, .995))}
    b = {**fit(join(pick(1) + pick(2))), **limits}
    normal = false = episodes = 0
    per = {}
    for run in [r for r in runs if r["seed"] == 3]:
        flag, truth = flags(b, run["X"]), run["y"] != "none"
        false += int(flag[~truth].sum()); normal += int((~truth).sum()); episodes += sim.episodes(flag & ~truth)
        if truth.any():
            s = per.setdefault(run["folder"], [0, 0, 0, 0])
            s[0] += 1; s[1] += int(flag[truth].any()); s[2] += int(truth.sum()); s[3] += int(flag[truth].sum())
    res = {"trained_on": "normal runs only, seeds 1-2", "false_alarm_rate": false / normal,
           "false_warnings_per_hour": episodes / (normal * sim.STEP / 50 / 3600),
           "attack_time_flagged": sum(s[3] for s in per.values()) / sum(s[2] for s in per.values()),
           "runs_flagged": sum(s[1] for s in per.values()), "attack_runs": sum(s[0] for s in per.values()),
           "per_attack": {k: {"runs": f"{s[1]}/{s[0]}", "time": round(s[3] / s[2], 2)} for k, s in sorted(per.items())}}
    joblib.dump(b, "models/novelty.joblib", compress=3)
    Path("results_novelty.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
