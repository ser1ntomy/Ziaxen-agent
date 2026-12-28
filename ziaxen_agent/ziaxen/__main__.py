"""python -m ziaxen replay [--ros2 FILE.csv] [--can DIR] [--sensor DIR]
   python -m ziaxen feedback --incident ZX-0001 --verdict false_alarm"""
import argparse
import json
from pathlib import Path
import rtps
import can_ids
from . import agents, analyst, mitigate
from .alarm import raise_alarms
from .rl import Policy


def replay(a):
    findings = []
    if a.gem:
        findings += agents.GemAgent().analyze(a.gem)
    if a.sim:
        findings += agents.SimAgent().analyze(a.sim)
    if a.ros2:
        cmd, arp = rtps.load(a.ros2)
        ros, name = agents.Ros2Agent(), Path(a.ros2).stem
        findings += ros.analyze(cmd, name, arp)
        findings += agents.NetworkAgent(ros.pairs).analyze(arp, name)
    if a.can:
        findings += agents.CanAgent().analyze(can_ids.load(a.can), "can")
    if a.sensor:
        findings += agents.SensorAgent().analyze(a.sensor)
    reports = analyst.run(findings)
    Path("incidents.json").write_text(json.dumps(reports, indent=2, default=str))
    raise_alarms(reports, a.show)
    print(f"{len(findings)} findings -> {len(reports)} incidents (incidents.json, incidents.db)")


p = argparse.ArgumentParser(prog="ziaxen")
p.add_argument("command", choices=["replay", "feedback", "mitigate"])
p.add_argument("--gem"); p.add_argument("--sim"); p.add_argument("--ros2"); p.add_argument("--can"); p.add_argument("--sensor")
p.add_argument("--approve", metavar="YOUR_NAME"); p.add_argument("--incident"); p.add_argument("--verdict", choices=["attack", "false_alarm"])
p.add_argument("--show", type=int, default=5)
args = p.parse_args()
def feedback(a):
    if not (a.incident and a.verdict):
        p.error("feedback needs --incident and --verdict")
    report = next((r for r in json.loads(Path("incidents.json").read_text()) if r["incident_id"] == a.incident), None)
    states = {e["rl_state"] for e in (report or {}).get("evidence", []) if "rl_state" in e}
    if not states:
        p.error("that incident has no reinforcement-learning decision")
    policy = Policy.load("models/policy.json")
    for s in states:
        policy.feedback(s, a.verdict == "attack")
    policy.save("models/policy.json")
    print(f"Policy updated for {len(states)} situation(s).")


def respond(a):
    report = next((r for r in json.loads(Path("incidents.json").read_text()) if r["incident_id"] == a.incident), None)
    if not report:
        p.error("give --incident with an id from incidents.json")
    out = mitigate.approve(report, a.approve) if a.approve else mitigate.plan(report)
    print(f"{out['incident_id']}: {out['advice']}")
    for i, s in enumerate(out["steps"], 1):
        print(f"  {i}. {s['step']}  (undo: {s['undo']})")
    print(f"Approved by {out['approved_by']}; logged. A person must carry out the steps." if a.approve
          else "Proposal only. Add --approve YOUR_NAME to record approval.")


if args.command == "mitigate":
    respond(args)
elif args.command == "replay":
    replay(args)
elif args.command == "feedback":
    feedback(args)
