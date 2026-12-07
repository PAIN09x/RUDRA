"""Summarize numeric readings into contiguous half-open buckets."""

from collections import Counter
from collections.abc import Iterable
from math import floor


def histogram(readings: Iterable[float], width: float) -> dict[int, int]:
    if width <= 0:
        raise ValueError("Histogram width must be positive")
    counts = Counter(floor(reading / width) for reading in readings)
    return dict(sorted(counts.items()))
