# Ziaxen AI Security Agent (prototype)

An AI agent that looks for cyberattacks in **recorded** autonomous vehicle and robot data. It raises
an alarm, groups alerts into incidents, shows evidence and proposes mitigation for a person to approve.

> It blocks nothing, has not been tested live, and its false alarm rates are too high for real use.

## How it works
    data -> detector agents -> alarm -> incidents -> proposed steps -> engineer approves and acts

| Input | Detects | Method |
|---|---|---|
| RTPS (ROS 2) CSV | Command injection | Random Forest, Isolation Forest, Q-learning |
| RTPS (ROS 2) CSV | ARP spoofing | IP-MAC rule |
| HCRL CAN | Flood, gear and RPM spoofing, fuzzing | Random Forest, normal-value whitelist |
| GEM-CAN | Flood | Unknown-ID rule |
| comma2k19 sensors | Noise, drift, jump, freeze, replay | Random Forest, exact-copy rule |
| Isaac Sim run | 17 attack types (missed contact is not detected) | Random Forest, replay rule |
| Isaac Sim run | Unusual patterns | Isolation Forest, trained on normal runs |

## Setup (Python 3.12)
    python -m venv .venv
    .venv\Scripts\activate            # Mac/Linux: source .venv/bin/activate
    pip install -r requirements.txt

## Run
Use your own paths and keep the quotes.

    python -m ziaxen replay --ros2 "path/to/ARP + Command Injection_1200_labled.csv"
    python -m ziaxen replay --gem "path/to/GEM_CAN_Dataset_R2"
    python -m ziaxen replay --sim "path/to/one_Isaac_run_folder"
    python -m ziaxen replay --sensor "path/to/comma2k19-master"
    python -m ziaxen replay --can data

Inputs can be combined in one command. Each run replaces `incidents.json`.
The comma2k19 sample has no attacks, so no alarm is expected.

## Respond to an incident
    python -m ziaxen mitigate --incident ZX-0001
    python -m ziaxen mitigate --incident ZX-0001 --approve YOUR_NAME
    python -m ziaxen feedback --incident ZX-0001 --verdict false_alarm   # ROS 2 incidents only

The agent records approval. A person carries out each step.

## Results on recorded data
| Detector | Attacks caught | False alarms |
|---|---|---|
| ROS 2 command injection | 217 of 222 episodes, 61% of attack windows | 22% of normal windows |
| ARP spoofing | 100% (one attacker device) | 0% |
| HCRL CAN | about 100% (repetitive attacks) | 0.01% |
| GEM flood | 100% of flood messages | 0% of normal messages |
| Sensor faults (injected) | noise 80%, drift 50%, jump 84%, freeze 100%, replay 97% | 0% on a very short test |
| Isaac Sim | 92 of 99 runs, 75% of attack time | 1.1%, about 42 per hour |
| Isaac unusual patterns | 83 of 99 runs | about 70 warnings per hour |

Test data was looked at while improving the models, so treat RTPS and Isaac figures as optimistic.
More detail is in [REPORT.md](REPORT.md).

## Retrain (optional)
    python train_stream.py path/to/RTPS/Dataset/CSV    # ROS 2
    python sim.py path/to/AI_team_data                 # Isaac
    python novelty.py path/to/AI_team_data             # Isaac unusual patterns
    python run.py --data data                          # CAN and sensors
    python gem.py path/to/GEM_CAN_Dataset_R2           # GEM flood check

## Tests
    pip install pytest
    python -m pytest -q

## Project layout
| Path | Contents |
|---|---|
| `ziaxen/` | The agent: detectors, alarm, incidents, Q-learning, mitigation |
| `models/` | Trained models |
| `*.py` (top level) | Training and data loading |
| `results*.json` | Saved test results |

## Data
Datasets are not included.
- [RTPS Attack Dataset](https://arxiv.org/abs/2311.14496)
- [GEM-CAN](https://digitalcommons.odu.edu/ece_fac_pubs/600)
- [comma2k19](https://github.com/commaai/comma2k19)
- HCRL: a [third-party subset](https://github.com/hani-ravindra/SDV-Cybersecurity-IDS) was used (`get_data.sh`)
- Isaac Sim: the team's own simulation data

Camera, radar, LiDAR and drone data are not used.

## Limits
- Recorded data only; no live ROS 2 or vehicle testing.
- Little real driving data (about 60 seconds).
- Brake and steering tampering in GEM-CAN are not detected.
- New kinds of attack can be missed.

## Licences and safety
RTPS and HCRL are for non-commercial use. Check licences and get approval before sharing the models
or using them in a company product. Load only model files you trust: joblib files can run code.
