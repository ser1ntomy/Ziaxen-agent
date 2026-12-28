"""ROS 2 command injection (ML) and ARP spoofing (rule) on the HCRL RTPS dataset (CC BY-NC).
Train: 180/300/600 s recordings. Test: separate 1200 s recordings.
IP and MAC addresses are NOT model features: they would identify the test bed, not the attack."""
import ast, struct, sys
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import precision_recall_fscore_support

COLS = ["Time", "Source_IP", "Destination_IP", "Source_MAC", "ARP_OPCode", "ARP_Attack",
        "writerSeqNumLow", "writerEntityIdKey", "serializedData", "RTPS_Attack"]
TIMING = ["gap", "prev_gap", "seq_step", "seq_step2", "seq_behind_max", "msgs_last_1s", "same_seq_count"]
PAYLOAD = TIMING + ["linear_x", "angular_z", "payload_changed"]
WITH_TWIN = TIMING + ["payload_changed", "twins", "came_first", "twin_gap", "off_linear", "off_angular", "more_odd_than_twin"]


def twist(s):
    try:
        b = ast.literal_eval(s)
        return (struct.unpack_from("<d", b, 0)[0], struct.unpack_from("<d", b, 40)[0]) if len(b) >= 48 else (np.nan, np.nan)
    except (ValueError, SyntaxError):
        return np.nan, np.nan


def load(path):
    cmd, arp = [], []
    for c in pd.read_csv(path, usecols=COLS, chunksize=200000, low_memory=False):
        cmd.append(c[c.writerEntityIdKey == 17])          # the command writer
        arp.append(c[c.ARP_OPCode == 2].drop(columns="serializedData"))
    return pd.concat(cmd, ignore_index=True), pd.concat(arp, ignore_index=True)


TWIN = ["twins", "came_first", "twin_gap", "off_linear", "off_angular", "more_odd_than_twin"]


def twin_features(d, run, lin, ang):
    """Injected commands reuse a real command's sequence number. Looks up to 4 messages ahead
    (about 0.5 s), so a live detector would decide that much later."""
    z = pd.DataFrame({"run": run, "ip": d.Destination_IP, "q": d.writerSeqNumLow, "t": d.Time,
                      "lin": lin, "ang": ang}, index=d.index)
    by = z.groupby(["run", "ip"], sort=False)
    off = {}
    for c in ("lin", "ang"):       # distance from the middle value of the surrounding commands
        mid = np.median(np.column_stack([by[c].shift(k).to_numpy() for k in (-4, -3, -2, -1, 1, 2, 3, 4)]), axis=1)
        off[c] = np.abs(z[c].to_numpy() - mid)
    total = pd.Series(np.nan_to_num(off["lin"] + off["ang"]), index=d.index)
    same = z.groupby(["run", "ip", "q"], sort=False)
    size = same.t.transform("size")
    other_total = (total.groupby([z.run, z.ip, z.q]).transform("sum") - total) / (size - 1).clip(lower=1)
    return {"twins": (size - 1).clip(upper=3), "came_first": (same.cumcount() == 0) & (size > 1),
            "twin_gap": (same.t.transform("max") - same.t.transform("min")).clip(upper=1),
            "off_linear": off["lin"], "off_angular": off["ang"],
            "more_odd_than_twin": np.where(size > 1, total - other_total, 0)}


def features(d):
    """Causal: each row uses only earlier messages of the same recording and destination."""
    run = ((d.Time.diff().abs() > 30) | (d.Time.diff() < -1)).cumsum()
    g = d.groupby([run, d.Destination_IP], sort=False)
    f = pd.DataFrame(index=d.index)
    f["gap"] = g.Time.diff()
    f["prev_gap"] = f.gap.groupby([run, d.Destination_IP]).shift()
    f["seq_step"] = g.writerSeqNumLow.diff()
    f["seq_step2"] = g.writerSeqNumLow.diff(2)
    f["seq_behind_max"] = g.writerSeqNumLow.cummax() - d.writerSeqNumLow
    sec = np.floor(d.Time)
    f["msgs_last_1s"] = d.groupby([run, d.Destination_IP, sec]).cumcount()
    f["same_seq_count"] = d.groupby([run, d.Destination_IP, d.writerSeqNumLow]).cumcount()
    codes = {s: twist(s) for s in d.serializedData.dropna().unique()}
    v = np.array([codes.get(s, (np.nan, np.nan)) for s in d.serializedData])
    f["linear_x"], f["angular_z"] = np.nan_to_num(v).clip(-1e6, 1e6).T
    f["payload_changed"] = (d.serializedData != g.serializedData.shift()).astype(int)
    for name, value in twin_features(d, run, f.linear_x, f.angular_z).items():
        f[name] = value
    return f.fillna(-1).astype("float32")


def score(y, p):
    pr, rc, f1, _ = precision_recall_fscore_support(y, p, average="binary", zero_division=0)
    return {"precision": float(pr), "recall": float(rc), "f1": float(f1),
            "false_alarm_rate": float(p[~y].mean()), "attack_rows": int(y.sum()), "rows": int(len(y))}


def train_eval(root):
    root = Path(root)
    Xtr, ytr, pairs, tests = [], [], set(), {}
    for n in (180, 300, 600):
        for f in sorted(root.glob(f"*_{n}_labled.csv")):
            cmd, arp = load(f)
            Xtr.append(features(cmd)); ytr.append(cmd.RTPS_Attack.eq("Attack"))
            if not f.name.startswith("ARP"):               # learn IP-MAC pairs from spoof-free files
                pairs |= set(zip(arp.Source_IP, arp.Source_MAC))
    X, y = pd.concat(Xtr, ignore_index=True), pd.concat(ytr, ignore_index=True)
    models = {name: RandomForestClassifier(40, min_samples_leaf=20, max_samples=.2, random_state=0,
                                           class_weight="balanced_subsample", n_jobs=-1).fit(X[cols], y)
              for name, cols in (("timing_and_sequence", TIMING), ("with_command_values", PAYLOAD))}
    for f in sorted(root.glob("*_1200_labled.csv")):
        cmd, arp = load(f)
        F, truth, r = features(cmd), cmd.RTPS_Attack.eq("Attack").to_numpy(), {}
        for name, cols in (("timing_and_sequence", TIMING), ("with_command_values", PAYLOAD)):
            r[name] = score(truth, models[name].predict(F[cols]))
        if len(arp):
            flag = np.array([p not in pairs for p in zip(arp.Source_IP, arp.Source_MAC)])
            r["arp_spoof_rule"] = score(arp.ARP_Attack.eq("Attack").to_numpy(), flag)
        tests[f.name.replace("_labled.csv", "")] = r
    return {"models": models, "arp_pairs": pairs}, tests


if __name__ == "__main__":
    import json
    bundle, res = train_eval(sys.argv[1])
    joblib.dump(bundle, "models/rtps.joblib", compress=3)
    Path("results_rtps.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))
