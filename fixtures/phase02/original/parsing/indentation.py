"""Measure leading spaces in a text block without parsing its language."""

from collections.abc import Iterable, Iterator


def indentation_widths(lines: Iterable[str]) -> Iterator[tuple[int, int]]:
    for line_number, line in enumerate(lines, start=1):
        if line.strip():
            prefix_length = len(line) - len(line.lstrip(" "))
            yield line_number, prefix_length
