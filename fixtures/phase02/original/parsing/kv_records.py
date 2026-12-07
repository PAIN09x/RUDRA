"""Read simple key-value records separated by blank lines."""

from collections.abc import Iterable, Iterator


def records(lines: Iterable[str]) -> Iterator[dict[str, str]]:
    current: dict[str, str] = {}
    for line_number, line in enumerate(lines, start=1):
        if not line.strip():
            if current:
                yield current
                current = {}
            continue
        key, marker, value = line.partition("=")
        key = key.strip()
        if not marker or not key or key in current:
            raise ValueError(f"Invalid field at line {line_number}")
        current[key] = value.strip()
    if current:
        yield current
