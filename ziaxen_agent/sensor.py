"""Sensor-stream faults (types 1-5, 8-11): real driving signals, injected faults."""
from pathlib import Path
import numpy as np
from sklearn.ensemble import RandomForestClassifier

STREAMS = {"accel": "IMU/accelerometer", "gyro": "IMU/gyro", "speed": "CAN/speed"}
ML_FAULTS = ["noise", "drift", "jump", "freeze", "replay"]
TIMING_FAULTS = ["delay", "drop", "duplicate", "clock_skew"]
WIN = 100  # messages per window (about 1 s)


def load(root):
    """Yield (segment, stream, t, values) for every comma2k19 segment under root."""
    for log in sorted(Path(root).rglob("processed_log")):
        for name, rel in STREAMS.items():
            if (log / rel / "value").exists():
                v = np.load(log / rel / "value")
                t = np.load(log / rel / "t")
                v = v.reshape(len(v), -1).astype(float)
                yield log.parent.name, name, t - t[0], v


def inject(kind, v, start, n, scale, rng):
    """Return a faulty copy of v. `scale` = typical sample-to-sample change on normal data."""
    v = v.copy()
    s = slice(start, start + n)
    if kind == "noise":
        v[s] += rng.normal(0, scale * rng.uniform(3, 8), v[s].shape)
    elif kind == "drift":  # steady offset or slow ramp
        off = scale * rng.uniform(15, 40) * rng.choice([-1, 1])
        ramp = np.linspace(0, 1, n)[:, None] if rng.random() < .5 else 1
        v[s] = v[s] + off * ramp
    elif kind == "jump":
        v[start + n // 2] += scale * rng.uniform(30, 100) * rng.choice([-1, 1])
    elif kind == "freeze":
        v[s] = v[start - 1]
    elif kind == "replay":
        back = int(rng.integers(3 * n, start))
        v[s] = v[back:back + n]
    return v


def features(v, i, scale):
    """Causal features of the window ending before index i (uses only the past)."""
    w, prev = v[i - WIN:i], v[max(0, i - 6 * WIN):i - WIN]
    d, pd_ = np.diff(w, axis=0) / scale, np.diff(prev, axis=0) / scale
    base = np.abs(pd_).mean() + 1e-6
    # replay: how closely does this window copy an earlier one?
    past = v[:i - WIN]
    match = 10.0
    if len(past) >= WIN:
        views = np.lib.stride_tricks.sliding_window_view(past, WIN, axis=0)
        dist = np.abs(views - w.T[None]).mean(axis=(1, 2))
        match = dist.min() / scale.mean()
    shift = np.abs(w.mean(0) - prev.mean(0)) / scale
    return [
        np.abs(d).mean(), np.abs(d).max(), np.abs(d).mean() / base,
        np.abs(d).max() / base, (np.abs(d).sum(1) == 0).mean(),
        shift.max(), (w.std(0) / (prev.std(0) + 1e-9)).max(),
        np.abs(w.mean(0) - v[i - 2 * WIN:i - WIN].mean(0)).max() / scale.mean(),
        match,
    ]


FEATURE_NAMES = ["mean_step", "max_step", "step_vs_recent", "spike_vs_recent",
                 "repeat_fraction", "shift_from_recent", "spread_ratio",
                 "shift_from_last_window", "closest_past_copy"]


def exact_copy(f):
    """An exact, non-constant copy of earlier data is a replay: a rule beats the model here."""
    return f[FEATURE_NAMES.index("closest_past_copy")] < 1e-9 and f[FEATURE_NAMES.index("repeat_fraction")] < .5


def make_set(v, lo, hi, scale, rng, trials):
    X, y = [], []
    for _ in range(trials):
        for kind in ["normal"] + ML_FAULTS:
            end = int(rng.integers(lo, hi))
            start = end - WIN
            bad = v if kind == "normal" else inject(kind, v, start, WIN, scale, rng)
            X.append(features(bad, end, scale))
            y.append(kind)
    return np.array(X), np.array(y)


def train_eval(root, seed=0):
    rng = np.random.default_rng(seed)
    data = list(load(root))
    if not data:
        raise SystemExit(f"No comma2k19 segments under {root}")
    parts, scales = {"train": [], "val": [], "test": []}, {}
    for seg, name, t, v in data:
        n = len(v)
        scale = np.median(np.abs(np.diff(v[:n // 2], axis=0)), axis=0)
        scale = np.maximum(scale, v[:n // 2].std(0) * .01 + 1e-6)
        scales[name] = scale
        # time-ordered split, no window crosses a boundary
        for split, lo, hi, k in [("train", 6 * WIN, int(.55 * n), 250),
                                 ("val", int(.55 * n) + WIN, int(.7 * n), 80),
                                 ("test", int(.7 * n) + WIN, n, 150)]:
            parts[split].append(make_set(v, lo, hi, scale, rng, k))
    sets = {k: tuple(np.concatenate(z) for z in zip(*p)) for k, p in parts.items()}
    X, y = sets["train"]
    model = RandomForestClassifier(200, min_samples_leaf=3, random_state=seed, n_jobs=-1).fit(X, y)
    normal = list(model.classes_).index("normal")
    Xv, yv = sets["val"]
    thr = float(np.quantile(1 - model.predict_proba(Xv[yv == "normal"])[:, normal], .99))
    Xt, yt = sets["test"]
    prob = model.predict_proba(Xt)
    copied = np.array([exact_copy(f) for f in Xt])
    flag = ((1 - prob[:, normal]) > thr) | copied
    result = {"threshold": thr, "false_alarm_rate": float(flag[yt == "normal"].mean()),
              "faults": {}}
    for k in ML_FAULTS:
        m = yt == k
        result["faults"][k] = {"detected": float(flag[m].mean()),
                               "named_correctly": float((np.where(copied, "replay", model.classes_[prob.argmax(1)])[m] == k).mean())}
    return {"model": model, "threshold": thr, "scales": scales}, result


def timing_findings(stamp, recv, period, max_age):
    """Types 8-11 are exact checks, so plain rules (no ML). Needs a receive time."""
    out = []
    age = recv - stamp
    if np.median(age) > max_age:
        out.append(("delay", float(np.median(age))))
    if np.median(age) < -max_age:
        out.append(("clock_skew", float(np.median(age))))
    gaps = np.diff(stamp)
    if (gaps > 3 * period).any():
        out.append(("drop", float(gaps.max())))
    if (gaps == 0).any():
        out.append(("duplicate", int((gaps == 0).sum())))
    return out
