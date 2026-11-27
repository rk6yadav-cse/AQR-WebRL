from __future__ import annotations


class LinearEpsilonSchedule:
    def __init__(self, start: float, end: float, decay_steps: int):
        self.start = start
        self.end = end
        self.decay_steps = max(1, decay_steps)

    def value(self, step: int) -> float:
        ratio = min(1.0, max(0.0, step / self.decay_steps))
        return self.start + ratio * (self.end - self.start)
