from collections import deque
from typing import Any, Dict, List

from accel import same_objects
from entity.path import Path
from entity.station import Station
from graph.node import Node

# One cached graph: the station and path lists it was built from, each path's
# (path, is_being_created, is_looped, stations) as built, and the graph.
# Holding the objects keeps identity comparison meaningful while the entry lives.
_cache: (
    tuple[tuple[Any, ...], tuple[Any, ...], tuple[Any, ...], Dict[Station, Node]] | None
) = None


def _lines(paths: List[Path]) -> tuple[Any, ...]:
    return tuple(
        (path, True, False, ())
        if path.is_being_created
        else (path, False, bool(path.is_looped), tuple(path.stations))
        for path in paths
    )


def _same_topology(stations: List[Station], paths: List[Path]) -> bool:
    """Whether the cached graph was built from these stations and lines, by identity."""

    cached_stations, cached_paths, lines, _ = _cache
    if len(stations) != len(cached_stations) or len(paths) != len(cached_paths):
        return False
    if not same_objects(stations, cached_stations):
        return False
    for path, (cached, created, looped, line) in zip(paths, lines):
        if path is not cached or bool(path.is_being_created) is not created:
            return False
        if created:
            continue
        line_stations = path.stations
        if (
            bool(path.is_looped) is not looped
            or len(line_stations) != len(line)
            or not same_objects(line_stations, line)
        ):
            return False
    return True


def build_station_nodes_dict(stations: List[Station], paths: List[Path]):
    """The station graph, rebuilt only when stations or path topology change.

    Each call returns its own dict, but the Nodes are shared until a station,
    a path, or a path's station list changes, so they must stay read-only once
    built: ``bfs`` memoizes routes on them, and travel plans keep them.
    """

    global _cache
    if _cache is None or not _same_topology(stations, paths):
        _cache = (
            tuple(stations),
            tuple(paths),
            _lines(paths),
            _build_station_nodes_dict(stations, paths),
        )
    return dict(_cache[3])


def _build_station_nodes_dict(stations: List[Station], paths: List[Path]):
    station_nodes: List[Node] = []
    connections: List[List[Node]] = []
    station_nodes_dict: Dict[Station, Node] = {}

    for station in stations:
        node = Node(station)
        station_nodes.append(node)
        station_nodes_dict[station] = node
    for path in paths:
        if path.is_being_created:
            continue
        connection = []
        for station in path.stations:
            station_nodes_dict[station].paths.add(path)
            connection.append(station_nodes_dict[station])
        if path.is_looped and len(connection) > 1:
            connection.append(connection[0])
        connections.append(connection)

    while len(station_nodes) > 0:
        root = station_nodes[0]
        for connection in connections:
            for idx in range(len(connection)):
                node = connection[idx]
                if node == root:
                    if idx - 1 >= 0:
                        root.neighbors.add(connection[idx - 1])
                    if idx + 1 <= len(connection) - 1:
                        root.neighbors.add(connection[idx + 1])
        station_nodes.remove(root)
        station_nodes_dict[root.station] = root

    return station_nodes_dict


def bfs(start: Node, end: Node) -> List[Node]:
    # A graph's neighbor sets are fixed once built and equality is by station,
    # so the route from ``start`` depends only on ``end.station``.
    routes = start.routes
    route = routes.get(end.station)
    if route is None:
        route = routes[end.station] = tuple(_bfs(start, end))
    return list(route)


def _bfs(start: Node, end: Node) -> List[Node]:
    queue = deque([(start, [start])])
    visited = {start}

    while queue:
        node, path = queue.popleft()

        if node == end:
            return path

        for neighbor in node.neighbors:
            if neighbor not in visited:
                visited.add(neighbor)
                queue.append((neighbor, path + [neighbor]))

    return []
