from ziaxen import analyst
from ziaxen.core import Finding


def f(agent="ros2", start=0.0, stream="a", kind="command_injection", method="ml"):
    return Finding(agent, kind, "x", start, start + 10, method, "o", "e", {}, stream)


def test_streams_never_merge():
    assert len(analyst.correlate([f(stream="a"), f(stream="b")])) == 2


def test_incident_length_is_capped():
    assert len(analyst.correlate([f(start=10.0 * i) for i in range(400)])) >= 3


def test_two_agents_raise_confidence(tmp_path):
    r = analyst.run([f(), f("network", kind="arp_spoof", method="baseline")], str(tmp_path / "i.db"))
    assert len(r) == 1 and r[0]["level"].startswith("high") and r[0]["automatic_action_taken"] is False


def test_single_model_hit_is_not_called_an_attack(tmp_path):
    assert analyst.run([f()], str(tmp_path / "i.db"))[0]["level"].startswith("unusual")


def test_q_learning_learns_and_takes_feedback():
    from ziaxen.rl import Policy
    seq = [(0.0, 0.0, False, False)] * 20 + [(0.8, 0.5, False, True)] * 20
    p = Policy(.5)
    p.train([seq])
    assert p.act(0.8, 0.5, False, 1)[0] == 1 and p.act(0.0, 0.0, False, 0)[0] == 0
    s = p.act(0.8, 0.5, False, 1)[1]
    for _ in range(30):
        p.feedback(s, was_attack=False)
    assert p.act(0.8, 0.5, False, 1)[0] == 0


def test_persistence_and_replay_rule():
    import numpy as np, sim
    score = np.array([.9, 0, 0, .9, .9, .9, 0])
    assert sim.persist(score > .5, 3).tolist() == [False] * 5 + [True, False]
    assert sim.alarms_for(score, np.array([0, .9, 0, 0, 0, 0, 0]), .5, 3)[1]


def test_mitigation_needs_a_named_person_and_executes_nothing(tmp_path):
    import pytest
    from ziaxen import mitigate
    inc = {"incident_id": "ZX-0001", "attack_categories": ["arp_spoof"], "level": "suspicious"}
    assert mitigate.plan(inc)["executed_by_agent"] is False
    with pytest.raises(ValueError):
        mitigate.approve(inc, " ", tmp_path / "log")
    assert mitigate.approve(inc, "Asha", tmp_path / "log")["approved_by"] == "Asha"


def test_alarm_names_the_attack_and_stays_quiet_when_clean(capsys):
    from ziaxen.alarm import raise_alarms
    raise_alarms([])
    assert "No attack detected" in capsys.readouterr().out
    raise_alarms([{"level": "suspicious", "severity": "high", "incident_id": "ZX-0001", "timestamp": "t",
                   "attack_categories": ["arp_spoof"], "affected": ["robot"]}])
    assert "ALARM - ATTACK SUSPECTED: ARP SPOOF" in capsys.readouterr().out
