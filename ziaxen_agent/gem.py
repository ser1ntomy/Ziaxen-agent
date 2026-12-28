"""CAN flood on the GEM e6 (autonomous vehicle). Rule learned from normal driving only.
Brake/steering 'tampering' is deliberately NOT scored: see README."""
import json, sys
from pathlib import Path
import pandas as pd

root = Path(sys.argv[1])
read = lambda n: pd.read_csv(root / n, dtype={"arbitration_id": str})
normal, attack = read("GEM_Normal_Driving_Raw_Labeled.csv"), read("GEM_Attack_Scenario_Raw_Labeled.csv")
half = len(normal) // 2
known = set(normal.arbitration_id[:half])          # learned on first half only


def unknown(d):
    return ~d.arbitration_id.isin(known)


res = {"dos_flagged": float(unknown(attack[attack.Attack_Type == "DoS"]).mean()),
       "false_alarms_second_half_normal_driving": float(unknown(normal[half:]).mean()),
       "false_alarms_normal_frames_in_attack_file": float(unknown(attack[attack.Attack_Type == "Normal"]).mean())}
Path("results_gem.json").write_text(json.dumps(res, indent=2))
print(json.dumps(res, indent=2))
