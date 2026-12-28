# Ziaxen: ROS 2 and vehicle security agent (advisory only)

## The problem
An unapproved device on a robot's network may see topics, read data or send commands.

## Design
```mermaid
flowchart LR
  A[ROS 2 traffic / CAN / sensors / simulation] --> B[Detection agents:<br>network, ROS 2, CAN, sensor, simulation]
  B --> C[Q-learning alert policy<br>ROS 2 only]
  B --> D[Correlate into incidents]
  C --> D
  D --> E[Investigate and advise]
  E --> F[incidents.json / incidents.db]
  F --> G[Engineer]
  G -- feedback --> C
```

## Run
    python train_stream.py /path/to/RTPS/Dataset/CSV
    python -m ziaxen replay --ros2 "file.csv" --can data --sensor data
    python -m ziaxen feedback --incident ZX-0001 --verdict false_alarm
Set ZIAXEN_OLLAMA_MODEL to add optional LLM explanations (not tested here).
The CAN and sensor models come from `python run.py --data data`.

## Reinforcement learning and ROS 2 results
Tabular Q-learning decides whether a 10 s window raises an alert. Trained on 600 s, tested on 1200 s.
The classifier now uses messages that share a sequence number (decides about 0.5 s later).

| Test on 1200 s, official labels | Before | Now |
|---|---|---|
| Normal windows flagged | 19% | 22% |
| Attack windows caught | 50% | 61% |
| Attack episodes caught (of 222) | 202 | 217 |

Precision is 89%. One random seed. The test recordings had been seen in earlier runs.

**Possible label problem (unconfirmed).** 1,405 of 3,480 "normal" windows contain commands that reuse a
sequence number with a different value, the same pattern as the labelled injections. 761 of the 765
false alarms are in those windows; in the other 2,075 there are 4. These may be unlabelled injections,
or something legitimate the dataset does not explain. Ask the dataset authors before claiming either.
The official figure remains 22%.

## Attacks and how each is detected
| Attack | Method | Status |
|---|---|---|
| Command injection (ROS 2) | ML + Q-learning | real data, high false alarms |
| ARP spoofing | learned IP-MAC pairs | real data, one attacker device |
| CAN flood, spoof, fuzzy | ML + normal-traffic whitelist | real data; frames are repetitive |
| Sensor noise, drift, jump, freeze, replay | ML + rule | injected faults, 60 s of driving |
| Unknown node, subscriber, parameter, service abuse | simulation model | Isaac data only |
| Delay, drop, duplicate, clock skew | rule in sensor.py | not connected to the agent |
| False or missed contact | - | not covered |

## Not done
Live monitoring (recorded data only); SROS 2; DDS participant monitoring; packet capture (Scapy, Zeek,
Suricata); autoencoder; GPS, battery and software-update checks; API.

## Out of scope
Camera, radar and LiDAR: left out because of their very large data size.

## Licences
RTPS (CC BY-NC) and HCRL are non-commercial. Check before any company use.

## Team simulation data (Isaac Sim) - report separately from the public-data results
Simulated. Trained on seeds 1 and 2, tested on seed 3 (seen in earlier runs).

| | Before | Now |
|---|---|---|
| Attack time caught | 73% | 75% |
| Attack runs detected (of 99) | 90 | 92 |
| False alarm episodes per hour | 43 | 42 |

The gain comes from an exact-repeat rule for replay (bit-exact IMU turn rates).

| Attack | Runs detected | Windows caught |
|---|---|---|
| 01_noise | 9/9 | 97% |
| 02_bias_drift | 7/9 | 34% |
| 03_jump | 9/9 | 21% |
| 04_freeze | 3/3 | 97% |
| 05_replay | 3/3 | 97% |
| 06_false_contact | 3/3 | 31% |
| 07_missed_contact | 0/3 | 0% |
| 08_delay | 9/9 | 96% |
| 09_drop | 8/9 | 79% |
| 10_duplicate | 9/9 | 92% |
| 11_clock_skew | 9/9 | 96% |
| 12_flood | 9/9 | 98% |
| 13_spoof | 3/3 | 100% |
| 14_unauthorized_node | 3/3 | 42% |
| 15_unauthorized_subscription | 2/3 | 66% |
| 16_param_tamper | 3/3 | 99% |
| 17_service_abuse | 3/3 | 98% |

Q-learning matches the plain threshold on this data. No sensor noise in the simulator, so the
exact-repeat rule in particular would not carry over to real, noisy sensors unchanged.

## GEM-CAN in the agent
    python -m ziaxen replay --gem /path/to/GEM_CAN_Dataset_R2
Flood only (unknown CAN IDs). Brake and steering tampering are not detected.

## One command, all inputs
    python -m ziaxen replay --ros2 rtps.csv --gem GEM_DIR --can data --sensor data --sim RUN_DIR

## Mitigation (human approved)
    python -m ziaxen mitigate --incident ZX-0001
    python -m ziaxen mitigate --incident ZX-0001 --approve YOUR_NAME
The agent proposes steps with an undo for each and logs who approved. It executes nothing.
The steps have not been tried on a real robot or vehicle; a safety engineer should review them.


## Class imbalance
| Model | Handling | Effect |
|---|---|---|
| ROS 2 classifier | class weighting | already in place |
| Sensor | equal numbers of normal and each fault | already in place |
| CAN | class weighting added | no change in test results |
| Isaac | unweighted model detects, balanced model names | detection unchanged (75%, 1.1% false alarms) |

Isaac naming, seed 3: average over attack types 92.1% -> 92.5%, overall 93.1% -> 92.9%;
missed contact named 17% -> 29%, jump 80% -> 76%. On training data, weighting the detector itself
cut detection from 78% to 71%, so it was not used. SMOTE was not tried. ARP and GEM are rules.

## Unusual patterns (Isaac data only)
    python novelty.py /path/to/AI_team_data
Learns only from normal runs (no attack examples) and raises a WARNING for behaviour unlike them,
when it persists for 1.5 s. Test on seed 3: 83 of 99 attack runs, 76% of attack time, 6% of normal
time flagged (about 70 false warnings per hour). Jump, drift and missed contact are weak or missed.
Noisy: treat warnings as "check this", not as confirmed attacks. No equivalent for sensor data.
