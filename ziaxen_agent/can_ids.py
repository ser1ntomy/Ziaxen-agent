"""CAN attacks on a real car: flood (DoS), spoof (gear, RPM), fuzzy injection."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

BYTES = [f"Data_{i}" for i in range(8)]


def load(root):
    path = next(Path(root).rglob("can_intrusion_clean.csv"), None)
    if path is None:
        raise SystemExit(f"can_intrusion_clean.csv not found under {root}")
    d = pd.read_csv(path, dtype={"CAN_ID": str}).sort_values("Timestamp")
    d["id"] = d["CAN_ID"].apply(lambda x: int(x, 16))
    return d.reset_index(drop=True)


def X(d):
    # Timing columns are left out on purpose: the file is a subsample, so gaps are not real.
    return d[["id", "DLC"] + BYTES].to_numpy()


def split_by_time(d, frac=.7):
    rank = d.groupby("Attack_Type").cumcount() / d.groupby("Attack_Type")["id"].transform("size")
    return d[rank < frac], d[rank >= frac]


def fit(train, seed=0):
    return RandomForestClassifier(60, min_samples_leaf=2, max_samples=.3, class_weight="balanced_subsample",
                                  random_state=seed, n_jobs=-1).fit(X(train), train["Attack_Type"])


def whitelist(train):
    """Unknown-attack detector learned from normal traffic only: known IDs and byte ranges."""
    g = train[train.Attack_Type == "Normal"].groupby("id")[BYTES]
    return g.min(), g.max()


def outside(d, wl, k=1):
    lo, hi = wl
    a, b = lo.reindex(d["id"]).to_numpy(), hi.reindex(d["id"]).to_numpy()
    v = d[BYTES].to_numpy()
    return np.isnan(a).any(1) | (((v < a) | (v > b)).sum(1) >= k)


def pick_k(train):
    """Choose how many bytes must be out of range, using the last part of TRAINING data only."""
    early, late = split_by_time(train, .8)
    wl, normal = whitelist(early), late[late.Attack_Type == "Normal"]
    for k in (1, 2, 3, 4):
        if outside(normal, wl, k).mean() < .01:
            break
    return k


def train_eval(root):
    d = load(root)
    train, test = split_by_time(d)
    model, wl, k_min = fit(train), whitelist(train), pick_k(train)
    pred = model.predict(X(test))
    res = {"known_attacks": {}, "never_seen_attack": {}}
    for k in sorted(d.Attack_Type.unique()):
        m = (test.Attack_Type == k).to_numpy()
        flagged = float((pred[m] != "Normal").mean())
        uniq = len(d[d.Attack_Type == k].drop_duplicates(["id"] + BYTES))
        res["known_attacks"][k] = {"flagged": flagged, "distinct_frames_in_data": uniq}
    for k in [c for c in res["known_attacks"] if c != "Normal"]:
        other = fit(train[train.Attack_Type != k])
        held = test[test.Attack_Type == k]
        res["never_seen_attack"][k] = {
            "random_forest": float((other.predict(X(held)) != "Normal").mean()),
            "normal_whitelist": float(outside(held, wl, k_min).mean())}
    res["whitelist_false_alarm_rate"] = float(outside(test[test.Attack_Type == "Normal"], wl, k_min).mean())
    res["whitelist_min_bytes_out"] = k_min
    return {"model": model, "whitelist": wl, "min_bytes_out": k_min}, res
