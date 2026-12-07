"""Track the running average of a bounded measurement window."""

from collections import deque


class RollingAverage:
    """Keep a running total so every measurement takes constant time."""

    def __init__(self, capacity: int) -> None:
        if capacity < 1:
            raise ValueError("Window capacity must be positive")
        self.capacity = capacity
        self.values: deque[float] = deque()
        self.total = 0.0

    def add(self, value: float) -> float:
        if len(self.values) == self.capacity:
            self.total -= self.values.popleft()
        self.values.append(value)
        self.total += value
        return self.total / len(self.values)
