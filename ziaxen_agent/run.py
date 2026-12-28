"""python run.py --data data   ->   trains both detectors, writes models/ and results.json"""
import argparse, json
from pathlib import Path
import joblib
import can_ids, sensor

p = argparse.ArgumentParser()
p.add_argument("--data", default="data")
a = p.parse_args()
Path("models").mkdir(exist_ok=True)
results = {}
for name, mod in [("sensor", sensor), ("can", can_ids)]:
    bundle, results[name] = mod.train_eval(a.data)
    joblib.dump(bundle, f"models/{name}.joblib", compress=3)
Path("results.json").write_text(json.dumps(results, indent=2))
print(json.dumps(results, indent=2))
