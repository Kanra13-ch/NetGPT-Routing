"""A short history of selected answers adjusts the cloud threshold."""
from bisect import bisect_right
from collections import deque
from statistics import mean

from utils.actions import REQUIRED


def valid(action):
    if not isinstance(action, dict) or not isinstance(action.get("args"), dict):
        return False
    name = action.get("name")
    if name == "finish":
        return not action["args"]
    return (
        isinstance(name, str)
        and name in REQUIRED
        and all(k in action["args"] for k in REQUIRED[name])
    )


class Policy:
    def __init__(self, threshold, calibration=()):
        self.threshold = threshold
        self.history = deque(maxlen=5)
        self.calibration = sorted(calibration)

    def cutoff(self, network=None):
        if network is None:
            return self.threshold
        up, down, rtt = network
        quality = mean(self.history) if self.history else 0.5
        return min(
            4,
            max(
                1,
                self.threshold
                - 0.4 * rtt / 100
                + 0.4 * (up + down) / 200
                - 0.4 * quality,
            ),
        )

    def observe(self, score):
        if self.calibration:
            percentile = (
                0
                if score is None
                else bisect_right(self.calibration, score) / len(self.calibration)
            )
            self.history.append(percentile)

    def accept(self, action, score, network=None):
        return valid(action) and score is not None and score >= self.cutoff(network)
