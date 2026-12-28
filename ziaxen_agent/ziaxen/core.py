"""Shared record used by every agent. A Finding is evidence, never a conclusion."""
from dataclasses import dataclass, field


@dataclass
class Finding:
    agent: str          # network / ros2 / sensor / can
    kind: str           # attack category
    entity: str         # node, topic, IP, CAN ID or sensor
    start: float
    end: float
    method: str         # "ml", "rule" or "baseline"
    observed: str
    expected: str
    evidence: dict = field(default_factory=dict)
    stream: str = ""    # one recording or live session; incidents never cross streams
