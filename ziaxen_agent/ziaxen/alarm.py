"""Raise the alarm: attack name first, details after. ALARM for suspicious or confirmed, WARNING for weak."""


def message(report):
    weak = report["level"].startswith("unusual")
    head = "WARNING - unusual pattern, check it" if weak else "ALARM - ATTACK SUSPECTED"
    names = ", ".join(k.replace("_", " ") for k in report["attack_categories"])
    return (f"{head}: {names.upper()}\n"
            f"   id: {report['incident_id']} | severity: {report['severity']} | when: {report['timestamp']}\n"
            f"   affected: {', '.join(report['affected'])}")


def raise_alarms(reports, show=5):
    if not reports:
        print("No attack detected.")
        return
    order = {"high": 0, "medium": 1, "low": 2}
    ranked = sorted(reports, key=lambda r: order.get(r["severity"], 3))
    if any(not r["level"].startswith("unusual") for r in reports):
        print("\a", end="")          # terminal beep, if the terminal allows it
    for r in ranked[:show]:
        print(message(r))
    if len(ranked) > show:
        print(f"... and {len(ranked) - show} more in incidents.json")
