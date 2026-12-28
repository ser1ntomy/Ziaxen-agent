import numpy as np
from sensor import timing_findings


def test_timing():
    t = np.arange(100) * .01
    f = lambda s, r: [k for k, _ in timing_findings(s, r, .01, .05)]
    assert f(t, t) == []
    assert f(t, t + .5) == ["delay"]
    assert f(t + .5, t) == ["clock_skew"]
    assert f(np.delete(t, range(20, 40)), np.delete(t, range(20, 40))) == ["drop"]
    assert f(np.repeat(t, 2), np.repeat(t, 2)) == ["duplicate"]
