"""Train the ROS 2 part of the agent.  python train_stream.py /path/to/RTPS/Dataset/CSV
Classifier + Isolation Forest learn from the 180 s and 300 s recordings. The threshold and the
Q-learning policy learn from the 600 s ones. Everything is then tested once on 1200 s."""
import json, sys
from pathlib import Path
import joblib, numpy as np, pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestClassifier
import rtps
from ziaxen.agents import Ros2Agent, WINDOW
from ziaxen.rl import Policy

root = Path(sys.argv[1])
X, y, pairs = [], [], set()
for f in sorted(root.glob("*_180_labled.csv")) + sorted(root.glob("*_300_labled.csv")):
    cmd, arp = rtps.load(f)
    X.append(rtps.features(cmd)); y.append(cmd.RTPS_Attack.eq("Attack"))
    if not f.name.startswith("ARP"):
        pairs |= set(zip(arp.Source_IP, arp.Source_MAC))
X, y = pd.concat(X), pd.concat(y)
agent = Ros2Agent.__new__(Ros2Agent)
agent.pairs = pairs
agent.model = RandomForestClassifier(40, min_samples_leaf=20, max_samples=.3, random_state=0,
                                     class_weight="balanced_subsample", n_jobs=-1).fit(X[rtps.WITH_TWIN], y)
agent.forest = IsolationForest(n_estimators=100, contamination=.02, random_state=0, n_jobs=-1).fit(X[~y][rtps.TIMING])


def sequences(n):
    out = {}
    for f in sorted(root.glob(f"*_{n}_labled.csv")):
        cmd, arp = rtps.load(f)
        for x in agent.windows(cmd, arp):
            g = x.pop("g")
            attacked = g.RTPS_Attack.eq("Attack")
            x["truth"] = bool(attacked.any())
            x["first"] = float(g.Time[attacked].min()) if x["truth"] else None
            out.setdefault((f.name, x["run"], x["ip"]), []).append(x)
    return list(out.values())


val, test = sequences(600), sequences(1200)


def evaluate(seqs, decide):
    a, t, lat, episodes = [], [], [], 0
    for seq in seqs:
        prev, last, start, found = 0, None, None, False
        for x in seq:
            prev = decide(x, prev)
            a.append(prev); t.append(x["truth"])
            if x["truth"]:
                if last is None or x["t0"] - last > 30:
                    episodes, start, found = episodes + 1, x["first"], False
                last = x["t0"]
                if prev and not found:
                    lat.append(x["t0"] + WINDOW - start); found = True
    a, t = np.array(a, bool), np.array(t, bool)
    return {"precision": float((a & t).sum() / max(a.sum(), 1)), "recall": float((a & t).sum() / max(t.sum(), 1)),
            "false_alarm_rate": float(a[~t].mean()), "windows": int(len(t)), "normal_windows": int((~t).sum()),
            "episodes": episodes, "episodes_detected": len(lat),
            "median_latency_s": float(np.median(lat)) if lat else None}


def threshold(th):
    return lambda x, prev: int(x["share"] >= th)


def f1(r):
    return 2 * r["precision"] * r["recall"] / max(r["precision"] + r["recall"], 1e-9)


# operating point: best F1 among thresholds with at most 5% false alarms on validation
def pick(t):
    r = evaluate(val, threshold(t))
    return (r["false_alarm_rate"] <= .05, f1(r) if r["false_alarm_rate"] <= .05 else -r["false_alarm_rate"])


share = float(max(np.arange(.02, .91, .02), key=pick))
policy = Policy(share)
policy.train([[(x["share"], x["odd"], x["arp"], x["truth"]) for x in s] for s in val])
rl = lambda x, prev: policy.act(x["share"], x["odd"], x["arp"], prev)[0]
res = {"validation_fixed_threshold": evaluate(val, threshold(share)), "validation_q_learning": evaluate(val, rl),
       "window_s": WINDOW, "test": "separate 1200 s recordings",
       "fixed_threshold": {"share": share, **evaluate(test, threshold(share))},
       "q_learning": evaluate(test, rl),
       "isolation_forest_alone": evaluate(test, lambda x, p: int(x["odd"] >= .1)),
       "q_states_learned": len(policy.q)}
Path("models").mkdir(exist_ok=True)
joblib.dump({"model": agent.model, "forest": agent.forest, "arp_pairs": pairs}, "models/rtps_stream.joblib", compress=3)
policy.save("models/policy.json")
Path("results_stream.json").write_text(json.dumps(res, indent=2))
print(json.dumps(res, indent=2))
