"""Ziaxen team's Isaac Sim data (simulated, labelled, 17 attacks).
python sim.py /path/to/AI_team_data      train on seeds 1+2, test once on seed 3
Features are causal and contain no clock time or absolute position."""
import json, re, sys
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from ziaxen.rl import Policy

WIN, STEP, START = 50, 25, 15.0          # 1 s window, decision every 0.5 s, skip start-up
TOPICS = ("imu", "odom", "contact")


def features(run):
    """One row per decision, plus truth labels."""
    a = pd.read_csv(Path(run) / "aligned.csv.gz")
    t = pd.read_csv(Path(run) / "telemetry.csv.gz")
    cols = [c for c in a if c.split(".")[0] in TOPICS and not c.endswith(("age_s", "stamp_lag_s"))]
    v = a[cols].ffill().fillna(0)
    d = v.diff().fillna(0)
    roll = d.abs().rolling(WIN)
    f = {}
    mean, peak = roll.mean(), roll.max()
    still = (d == 0).astype(float).rolling(WIN).mean()
    long = d.abs().rolling(10 * WIN, min_periods=WIN).mean().shift(WIN)   # what was normal just before
    for c in cols:
        f[f"{c}|step"], f[f"{c}|peak"], f[f"{c}|still"] = mean[c], peak[c], still[c]
        f[f"{c}|peak_vs_past"] = peak[c] / (long[c] + 1e-3)
    f["contact"] = v["contact.data"].rolling(WIN).max()
    for k in TOPICS:
        for c in (f"{k}.age_s", f"{k}.stamp_lag_s"):
            if c in a:
                f[c + "|max"], f[c + "|min"] = a[c].rolling(WIN).max(), a[c].rolling(WIN).min()
    ends = np.arange(int(START * 50), len(a), STEP)
    ends = ends[a.sim_time_s.iloc[ends].to_numpy() - a.sim_time_s.iloc[0] >= START]
    X = pd.DataFrame(f).iloc[ends].reset_index(drop=True)
    # exact replay: does the newest second repeat an earlier one?
    for c in ("imu.linear_acceleration.x", "imu.angular_velocity.z", "odom.twist.twist.linear.x"):
        s = v[c].to_numpy()
        views = np.lib.stride_tricks.sliding_window_view(s, WIN)
        X[c + "|copy"] = [float(np.abs(views[max(0, e - 1000):e - 2 * WIN + 1] - s[e - WIN + 1:e + 1]).mean(1).min())
                          if e >= 3 * WIN else 1.0 for e in ends]
    # replay leaves bit-exact IMU turn rates from seconds earlier (changing values only)
    w = v[[f"imu.angular_velocity.{k}" for k in "xyz"]].to_numpy()
    moving = np.r_[False, np.any(np.abs(np.diff(w, axis=0)) > 1e-9, axis=1)]
    best = np.zeros(len(w))
    for lag in range(2 * WIN, min(20 * WIN, len(w) - WIN)):
        hit = np.r_[np.zeros(lag, bool), np.all(w[lag:] == w[:-lag], axis=1)] & moving
        total = np.r_[0, np.cumsum(hit)]
        best[WIN:] = np.maximum(best[WIN:], total[WIN + 1:] - total[1:-WIN])
    X["exact_repeat"] = best[ends] / WIN
    # network view, taken from the latest telemetry row at or before each decision
    skip = re.compile(r"sim_time|collector|hash|new_nodes|attack")
    num = t[[c for c in t.columns if not skip.search(c)]].select_dtypes("number")
    base = num[(t.sim_time_s - t.sim_time_s.iloc[0]).between(10, 25)].median()   # start-up baseline
    net = pd.concat([num.add_prefix("net|"), (num - base).add_prefix("netchange|")], axis=1)
    net["sim_time_s"] = t.sim_time_s
    X = pd.merge_asof(pd.DataFrame({"sim_time_s": a.sim_time_s.iloc[ends].to_numpy()}).join(X),
                      net.sort_values("sim_time_s"), on="sim_time_s")
    y = a.attack_type.iloc[ends].astype(str).to_numpy()
    return X.drop(columns="sim_time_s").astype("float32"), y, X.sim_time_s.to_numpy()


def load(root):
    runs = []
    for p in sorted(Path(root).rglob("aligned.csv.gz")):
        X, y, t = features(p.parent)
        runs.append({"name": p.parent.name, "folder": p.parent.parent.name, "X": X, "y": y, "t": t,
                     "seed": int(re.search(r"seed(\d+)", p.parent.name).group(1))})
    return runs


REPLAY = .3   # share of a second that is a bit-exact copy; never reached by normal training runs


def alarms_for(score, repeat, threshold, k):
    above = score > threshold
    return (persist(above, k) if k > 1 else above) | (repeat > REPLAY)


def attack_name(namer, X):
    keep = [i for i, c in enumerate(namer.classes_) if c != "none"]
    return namer.classes_[keep][namer.predict_proba(X)[:, keep].argmax(1)]


def persist(above, k, n=3):
    """Alert only when at least k of the last n decisions are above the threshold."""
    c = np.cumsum(np.r_[np.zeros(n), above.astype(int)])
    return (c[n:] - c[:-n]) >= k


def episodes(flag):
    return int((flag & ~np.r_[False, flag[:-1]]).sum())


def operating_point(oob, y, lengths, max_per_hour=45.0):
    """Chosen on TRAINING runs (out-of-bag): most attack time caught within the false alarm budget."""
    normal, edges = y == "none", np.r_[0, np.cumsum(lengths)]
    hours = normal.sum() * STEP / 50 / 3600
    best = None
    for th in np.quantile(oob[normal], [.95, .97, .98, .99, .995, .998]):
        for k in (1, 2, 3):
            flag = np.concatenate([persist(oob[a:b] > th, k) for a, b in zip(edges[:-1], edges[1:])])
            rate, recall = episodes(flag & normal) / hours, flag[~normal].mean()
            if rate <= max_per_hour and (best is None or recall > best[0]):
                best = (float(recall), float(th), k, float(rate))
    return best


def main(root):
    runs = load(root)
    train, test = [r for r in runs if r["seed"] < 3], [r for r in runs if r["seed"] == 3]
    cols = list(train[0]["X"].columns)
    assert not any("attack" in c for c in cols), "label column leaked into features"
    X = pd.concat([r["X"] for r in train])[cols].fillna(-1)
    y = np.concatenate([r["y"] for r in train])
    model = RandomForestClassifier(150, min_samples_leaf=3, max_samples=.5, oob_score=True,
                                   max_features="sqrt", random_state=0, n_jobs=-1).fit(X, y)
    # Class imbalance ("none" is far larger than any attack): weighting lowered detection, so the
    # unweighted model detects, and a class-balanced model names the attack type.
    namer = RandomForestClassifier(150, min_samples_leaf=3, max_samples=.5, max_features="sqrt",
                                   random_state=0, n_jobs=-1, class_weight="balanced").fit(X, y)
    none = list(model.classes_).index("none")
    oob = 1 - model.oob_decision_function_[:, none]
    # requiring 2-3 windows in a row was tried: fewer false alarms, but single jumps were lost
    threshold, k_needed = float(np.quantile(oob[y == "none"], .99)), 1
    train_rate = episodes((oob > threshold) & (y == "none")) / ((y == "none").sum() * STEP / 50 / 3600)
    policy, i, seqs = Policy(threshold), 0, []
    for r in train:
        n = len(r["y"])
        seqs.append([(oob[j], 0.0, False, r["y"][j - i] != "none") for j in range(i, i + n)])
        i += n
    policy.train(seqs, episodes=30)
    stats, alarms = {}, {"threshold": [0, 0], "q_learning": [0, 0]}
    for r in test:
        p = model.predict_proba(r["X"][cols].fillna(-1))
        score, truth = 1 - p[:, none], r["y"] != "none"
        flag, prev, rl = alarms_for(score, r["X"]["exact_repeat"].to_numpy(), threshold, k_needed), 0, []
        for s in score:
            prev, _ = policy.act(s, 0.0, False, prev)
            rl.append(bool(prev))
        named = np.where(r["X"]["exact_repeat"] > REPLAY, "replay", attack_name(namer, r["X"][cols].fillna(-1)))
        for key, a in (("threshold", flag), ("q_learning", np.array(rl))):
            alarms[key][0] += int(a[~truth].sum()); alarms[key][1] += int((~truth).sum())
        if truth.any():
            k = r["folder"]
            s = stats.setdefault(k, {"runs": 0, "detected_runs": 0, "windows": 0, "caught": 0, "named": 0, "delay": []})
            s["runs"] += 1; s["windows"] += int(truth.sum()); s["caught"] += int((flag & truth).sum())
            s["named"] += int((named[truth] == r["y"][truth]).sum())
            hits = np.flatnonzero(flag & truth)
            if len(hits):
                s["detected_runs"] += 1
                s["delay"].append(float(r["t"][hits[0]] - r["t"][np.flatnonzero(truth)[0]]))
    per = {k: {"runs": s["runs"], "runs_detected": s["detected_runs"], "windows_caught": s["caught"] / s["windows"],
               "named_correctly": s["named"] / s["windows"],
               "median_delay_s": float(np.median(s["delay"])) if s["delay"] else None}
           for k, s in sorted(stats.items())}
    hours = sum((r["y"] == "none").sum() for r in test) * STEP / 50 / 3600
    false_episodes = sum(episodes(alarms_for(1 - model.predict_proba(r["X"][cols].fillna(-1))[:, none],
                                             r["X"]["exact_repeat"].to_numpy(), threshold, k_needed) & (r["y"] == "none")) for r in test)
    total = sum(s["windows"] for s in stats.values())
    res = {"persist_k_of_3": k_needed, "train_false_episodes_per_hour": train_rate,
           "test_recall": sum(s["caught"] for s in stats.values()) / total,
           "test_false_episodes_per_hour": false_episodes / hours,
           "test_runs_detected": sum(s["detected_runs"] for s in stats.values()),
           "data": "Isaac Sim (simulated)", "train_seeds": [1, 2], "test_seed": 3,
           "train_runs": len(train), "test_runs": len(test), "threshold": threshold,
           "false_alarm_rate": {k: v[0] / v[1] for k, v in alarms.items()}, "per_attack": per}
    Path("models").mkdir(exist_ok=True)
    joblib.dump({"model": model, "namer": namer, "columns": cols, "threshold": threshold, "k": k_needed}, "models/sim.joblib", compress=3)
    Path("results_sim.json").write_text(json.dumps(res, indent=2))
    print({k: v for k, v in res.items() if k != "per_attack"})
    for k, s in per.items():
        print(f"{k:28s} runs {s['runs_detected']}/{s['runs']}  windows {s['windows_caught']:.2f}  named {s['named_correctly']:.2f}  delay {s['median_delay_s']}")


if __name__ == "__main__":
    main(sys.argv[1])
