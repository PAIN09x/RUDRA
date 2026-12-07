"""Find the first unweighted route between two graph vertices."""

from collections import deque
from collections.abc import Mapping, Sequence


def shortest_route(graph: Mapping[str, Sequence[str]], origin: str, destination: str) -> list[str]:
    parents: dict[str, str | None] = {origin: None}
    frontier = deque([origin])
    while frontier:
        vertex = frontier.popleft()
        if vertex == destination:
            route = [destination]
            parent = parents[vertex]
            while parent is not None:
                route.append(parent)
                parent = parents[parent]
            return list(reversed(route))
        for neighbor in graph.get(vertex, ()):
            if neighbor not in parents:
                parents[neighbor] = vertex
                frontier.append(neighbor)
    return []
