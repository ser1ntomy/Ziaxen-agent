"""Reinforcement learning (tabular Q-learning) for ONE decision: should this 10 s window alert?
State: what the detectors saw plus whether the previous window alerted. It only raises or
withholds an alert. It never controls the vehicle."""
import json
from pathlib import Path
import numpy as np

SHARE = [.01, .03, .06, .12, .25, .5]     # bins for share of messages flagged by the classifier
ODD = [.02, .1, .3]                        # bins for share flagged by the Isolation Forest
REWARD = {(1, True): 1.0, (0, False): 0.2, (1, False): -6.0, (0, True): -1.0}


def state(share, odd, arp, previous, bins=SHARE):
    return f"{np.digitize(share, bins)}{np.digitize(odd, ODD)}{int(arp)}{int(previous)}"


class Policy:
    def __init__(self, fallback, q=None, bins=SHARE):
        self.q, self.fallback, self.bins = q or {}, fallback, list(bins)   # fallback: threshold for unseen situations

    def act(self, share, odd, arp, previous):
        s = state(share, odd, arp, previous, self.bins)
        if s not in self.q:
            return int(share >= self.fallback), s
        return int(self.q[s][1] > self.q[s][0]), s

    def train(self, sequences, episodes=60, alpha=.1, gamma=.5, seed=0):
        """sequences: lists of (share, odd, arp, attacked) in time order."""
        rng = np.random.default_rng(seed)
        for e in range(episodes):
            eps, lr = max(.02, .5 * .93 ** e), alpha * .97 ** e
            for seq in sequences:
                prev = 0
                for i, (share, odd, arp, truth) in enumerate(seq):
                    s = state(share, odd, arp, prev, self.bins)
                    q = self.q.setdefault(s, [0.0, 0.0])
                    a = int(rng.integers(2)) if rng.random() < eps else int(q[1] > q[0])
                    target = REWARD[(a, truth)]
                    if i + 1 < len(seq):
                        target += gamma * max(self.q.get(state(*seq[i + 1][:3], a, self.bins), [0, 0]))
                    q[a] += lr * (target - q[a])
                    prev = a

    def feedback(self, s, was_attack, alpha=.2):
        """An engineer's verdict on an alert nudges the value of alerting in that situation."""
        q = self.q.setdefault(s, [0.0, 0.0])
        q[1] += alpha * (REWARD[(1, bool(was_attack))] - q[1])
        q[0] += alpha * (REWARD[(0, bool(was_attack))] - q[0])

    def save(self, path):
        Path(path).write_text(json.dumps({"fallback": self.fallback, "q": self.q, "bins": self.bins}, indent=1))

    @classmethod
    def load(cls, path):
        d = json.loads(Path(path).read_text())
        return cls(d["fallback"], d["q"], d.get("bins", SHARE))
