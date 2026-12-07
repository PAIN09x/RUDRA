"""Interpolate between ordered calibration samples."""

from bisect import bisect_left
from collections.abc import Sequence


def calibrate(positions: Sequence[float], values: Sequence[float], position: float) -> float:
    if len(positions) != len(values) or not positions:
        raise ValueError("Positions and values require the same nonzero length")
    if any(left >= right for left, right in zip(positions, positions[1:], strict=False)):
        raise ValueError("Positions must increase strictly")
    upper = bisect_left(positions, position)
    if upper == 0:
        return values[0]
    if upper == len(positions):
        return values[-1]
    lower = upper - 1
    fraction = (position - positions[lower]) / (positions[upper] - positions[lower])
    return values[lower] + fraction * (values[upper] - values[lower])
