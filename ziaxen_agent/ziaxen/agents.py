"""Detection agents. Each turns one kind of input into Findings."""
import numpy as np
import joblib
import can_ids
import rtps
import sensor
from .core import Finding
from .rl import Policy

WINDOW = 10.0  # seconds; one ROS 2 decision per window cuts single-message false alarms


class Ros2Agent:
    def __init__(self, model_path="models/rtps_stream.joblib", policy_path="models/policy.json"):
        b = joblib.load(model_path)
        self.model, self.forest, self.pairs = b["model"], b["forest"], b["arp_pairs"]
        self.policy = Policy.load(policy_path)

    def windows(self, cmd, arp=None):
        """One dict per (recording run, 10 s window, destination), in time order."""
        run = ((cmd.Time.diff().abs() > 30) | (cmd.Time.diff() < -1)).cumsum()
        F = rtps.features(cmd)
        d = cmd.assign(run=run, w=(cmd.Time // WINDOW) * WINDOW, flag=self.model.predict(F[rtps.WITH_TWIN]),
                       odd=self.forest.predict(F[rtps.TIMING]) == -1)
        bad = set()
        if arp is not None and len(arp):
            wrong = [p not in self.pairs for p in zip(arp.Source_IP, arp.Source_MAC)]
            bad = set((arp.Time[wrong] // WINDOW) * WINDOW)
        for (r, ip, w), g in d.groupby(["run", "Destination_IP", "w"], sort=True):
            if len(g) >= 10:
                yield {"run": int(r), "ip": ip, "t0": float(w), "share": float(g.flag.mean()),
                       "odd": float(g.odd.mean()), "arp": w in bad, "g": g}

    def analyze(self, cmd, name, arp=None):
        previous, key = 0, None
        for x in self.windows(cmd, arp):
            if (x["run"], x["ip"]) != key:
                key, previous = (x["run"], x["ip"]), 0
            previous, s = self.policy.act(x["share"], x["odd"], x["arp"], previous)
            if previous:
                g = x["g"]
                yield Finding("ros2", "command_injection", x["ip"], x["t0"], x["t0"] + WINDOW, "ml",
                              f"{int(g.flag.sum())} of {len(g)} command messages look injected",
                              "command timing and sequence like normal operation",
                              {"flagged_share": round(x["share"], 3), "unusual_share": round(x["odd"], 3),
                               "messages": int(len(g)), "rl_state": s}, f"{name}#{x['run']}")


class NetworkAgent:
    def __init__(self, pairs):
        self.pairs = pairs

    def analyze(self, arp, name):
        bad = arp[[p not in self.pairs for p in zip(arp.Source_IP, arp.Source_MAC)]]
        run = (bad.Time.diff().abs() > 30).cumsum()
        w = (bad.Time // WINDOW) * WINDOW
        for (r, t0, ip, mac), g in bad.groupby([run, w, "Source_IP", "Source_MAC"]):
            yield Finding("network", "arp_spoof", str(ip), float(t0), float(t0 + WINDOW), "baseline",
                          f"{len(g)} ARP replies say {ip} is at {mac}", "a learned IP-to-MAC pair",
                          {"ip": ip, "mac": mac, "replies": int(len(g))}, f"{name}#{int(r)}")


class CanAgent:
    def __init__(self, model_path="models/can.joblib"):
        self.b = joblib.load(model_path)

    def analyze(self, d, name):
        pred = self.b["model"].predict(can_ids.X(d))
        odd = can_ids.outside(d, self.b["whitelist"], self.b["min_bytes_out"])
        d = d.assign(kind=np.where(pred != "Normal", pred, np.where(odd, "unknown_can_anomaly", "")),
                     method=np.where(pred != "Normal", "ml", "baseline"),
                     w=(d.Timestamp // WINDOW) * WINDOW)
        for (t0, kind, method), g in d[d.kind != ""].groupby(["w", "kind", "method"]):
            if len(g) >= 5:
                ids = g.CAN_ID.value_counts().head(3).to_dict()
                yield Finding("can", kind, ",".join(ids), float(t0), float(t0 + WINDOW), method,
                              f"{len(g)} suspicious frames", "frames like the normal baseline",
                              {"frames": int(len(g)), "top_ids": ids}, name)


class SensorAgent:
    def __init__(self, model_path="models/sensor.joblib"):
        self.b = joblib.load(model_path)

    def analyze(self, root):
        m = self.b["model"]
        for seg, name, t, v in sensor.load(root):
            for end in range(6 * sensor.WIN, len(v), sensor.WIN):
                f = sensor.features(v, end, self.b["scales"][name])
                p = dict(zip(m.classes_, m.predict_proba([f])[0]))
                copied = sensor.exact_copy(f)
                if copied or 1 - p["normal"] > self.b["threshold"]:
                    kind = "replay" if copied else max((k for k in p if k != "normal"), key=p.get)
                    yield Finding("sensor", f"sensor_{kind}", name, float(t[end - sensor.WIN]),
                                  float(t[end - 1]), "rule" if copied else "ml", f"{kind}-like signal",
                                  "behaviour of the previous seconds",
                                  dict(zip(sensor.FEATURE_NAMES, map(float, f))), seg)


class SimAgent:
    """One Isaac Sim run folder (aligned.csv.gz + telemetry.csv.gz), all 17 attack types."""
    def __init__(self, model_path="models/sim.joblib"):
        self.b = joblib.load(model_path)

    def analyze(self, folder):
        import sim
        X, _, t = sim.features(folder)          # labels are ignored here
        m = self.b["model"]
        p = m.predict_proba(X[self.b["columns"]].fillna(-1))
        none = list(m.classes_).index("none")
        repeat = X["exact_repeat"].to_numpy()
        above = sim.alarms_for(1 - p[:, none], repeat, self.b["threshold"], self.b["k"])
        names = sim.attack_name(self.b["namer"], X[self.b["columns"]].fillna(-1))
        for row, at, alarm, copied, name in zip(p, t, above, repeat > sim.REPLAY, names):
            score = 1 - row[none]
            if alarm:
                kind = "replay" if copied else name
                yield Finding("sim", str(kind), "simulated ego vehicle data", float(at) - 1, float(at), "ml",
                              f"model score {score:.2f} for {kind}", "like the normal runs",
                              {"score": round(float(score), 3)}, str(folder))
        import novelty
        n = joblib.load("models/novelty.joblib")
        unusual = novelty.flags(n, X) & ~above          # only where the attack model is quiet
        for at, odd in zip(t, unusual):
            if odd:
                yield Finding("sim", "unusual_pattern", "simulated ego vehicle data", float(at) - 1, float(at),
                              "anomaly", "behaviour unlike any normal run", "like the normal runs", {}, str(folder))


class GemAgent:
    """GEM e6 CAN flood check: flags IDs never seen in normal driving. No tampering detection."""
    def analyze(self, root):
        import pandas as pd
        from pathlib import Path
        read = lambda n: pd.read_csv(Path(root) / n, dtype={"arbitration_id": str})
        known = set(read("GEM_Normal_Driving_Raw_Labeled.csv").arbitration_id)
        d = read("GEM_Attack_Scenario_Raw_Labeled.csv")        # labels are not used
        bad = d[~d.arbitration_id.isin(known)]
        for w, g in bad.groupby((bad.timestamp // (WINDOW * 1000)) * WINDOW):   # timestamps are ms
            if len(g) >= 5:
                ids = g.arbitration_id.value_counts().head(3).to_dict()
                yield Finding("can", "DoS", ",".join(ids), float(w), float(w + WINDOW), "baseline",
                              f"{len(g)} frames with IDs never seen in normal driving",
                              "only known IDs", {"frames": int(len(g)), "top_ids": ids}, "gem")

