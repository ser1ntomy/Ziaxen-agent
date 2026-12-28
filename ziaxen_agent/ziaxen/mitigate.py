"""Mitigation with a human in the loop. Builds a response plan and records approval.
It NEVER runs a command, blocks a device or stops the vehicle: a person carries out each step."""
import json
from datetime import datetime, timezone
from pathlib import Path

# attack -> list of (step, how to undo it)
PLANS = {
    "command_injection": [("Put the robot in operator-supervised safe mode, following the site procedure", "Return to normal mode"),
                          ("Allow only the approved publisher on the command topic (SROS 2 policy)", "Restore the previous policy")],
    "arp_spoof": [("Isolate the suspect MAC address at the switch", "Re-enable the switch port"),
                  ("Set fixed IP-to-MAC entries for robot and operator station", "Remove the fixed entries")],
    "DoS": [("Find and disconnect the flooding device from the CAN bus or gateway", "Reconnect after inspection")],
    "flood": [("Rate-limit or isolate the flooding sender", "Remove the limit")],
    "spoof": [("Stop trusting the affected source and use a backup source if one exists", "Trust the source again"),
              ("Isolate the unapproved publisher", "Reconnect it")],
    "replay": [("Ignore the affected sensor and use a backup if one exists", "Use the sensor again"),
               ("Require fresh timestamps and sequence checks on this stream", "Remove the check")],
    "unauthorized_node": [("Shut down the unknown node on its host", "Restart it if approved")],
    "eavesdropping": [("Restrict subscribe permission on the topic (SROS 2)", "Restore the previous policy")],
    "unauthorized_subscription": [("Restrict subscribe permission on the topic (SROS 2)", "Restore the previous policy")],
    "param_tamper": [("Restore the saved parameter set", "Reapply the changed values if they were intended")],
    "service_abuse": [("Block the calling node from the service", "Allow it again")],
    "delay": [("Check network load and the sender; reject messages older than the allowed age", "Remove the age limit")],
    "drop": [("Check the link and sender; switch to a backup source if one exists", "Return to the source")],
    "duplicate": [("Discard repeated messages and find the extra sender", "Remove the filter")],
    "clock_skew": [("Re-synchronise the clocks and reject out-of-range timestamps", "Remove the timestamp check")],
    "publisher_missing": [("Check the required node is running and restart it under the site procedure", "Stop the restarted node")],
}
PLANS["parameter_tampering"] = PLANS["param_tamper"]
PLANS["unusual_pattern"] = [("Check the raw data for that time before doing anything", "Nothing to undo")]
DEFAULT = [("Check the affected sensor and its wiring; use a backup source if one exists", "Return to the sensor")]


def plan(incident):
    steps = []
    for kind in incident["attack_categories"]:
        for step, undo in PLANS.get(kind, DEFAULT):
            if step not in [s["step"] for s in steps]:
                steps.append({"attack": kind, "step": step, "undo": undo})
    weak = incident["level"].startswith("unusual")
    return {"incident_id": incident["incident_id"], "steps": steps, "executed_by_agent": False,
            "advice": "Evidence is weak: verify before acting." if weak else "Verify the evidence, then act."}


def approve(incident, approver, log="mitigation_log.jsonl"):
    if not approver or not approver.strip():
        raise ValueError("an approver name is required")
    record = {**plan(incident), "approved_by": approver.strip(),
              "approved_at": datetime.now(timezone.utc).isoformat()}
    with Path(log).open("a") as f:
        f.write(json.dumps(record) + "\n")
    return record
