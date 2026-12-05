"""Road network between the suburbs and the city centre."""
from dataclasses import dataclass

import numpy as np

CONNECTOR = "Cross-town connector"
ORIGIN, DESTINATION = "Suburb", "Centre"


@dataclass(frozen=True)
class City:
    narrow_capacity: float = 1000.0     # bridge and tunnel, vehicles per hour
    highway_capacity: float = 6000.0
    ring_capacity: float = 3000.0
    connector_capacity: float = 4000.0
    narrow_time: float = 6.0            # free-flow minutes
    highway_time: float = 30.0
    ring_time: float = 24.0
    connector_time: float = 2.0
    alpha: float = 0.15
    beta: float = 4.0
    has_connector: bool = True


@dataclass(frozen=True)
class Network:
    link_names: list
    route_names: list
    routes: np.ndarray      # routes[e, r] = 1 when route r uses link e
    free_time: np.ndarray
    capacity: np.ndarray
    alpha: float
    beta: float

    def link_time(self, flow):
        """t(x) = t0 * (1 + alpha * (x / c) ** beta)"""
        return self.free_time * (1 + self.alpha * (flow / self.capacity) ** self.beta)

    def marginal_time(self, flow):
        """d/dx of x * t(x): own travel time plus the delay imposed on others."""
        return self.free_time * (1 + self.alpha * (self.beta + 1) * (flow / self.capacity) ** self.beta)


def _all_routes(links, node, visited):
    if node == DESTINATION:
        return [[]]
    found = []
    for index, (_, tail, head, _, _) in enumerate(links):
        if tail == node and head not in visited:
            found += [[index] + rest for rest in _all_routes(links, head, visited | {head})]
    return found


def build_network(city):
    links = [
        ("Bridge", "Suburb", "North", city.narrow_time, city.narrow_capacity),
        ("North highway", "North", "Centre", city.highway_time, city.highway_capacity),
        ("South highway", "Suburb", "South", city.highway_time, city.highway_capacity),
        ("Tunnel", "South", "Centre", city.narrow_time, city.narrow_capacity),
        ("Ring road west", "Suburb", "Ring", city.ring_time, city.ring_capacity),
        ("Ring road east", "Ring", "Centre", city.ring_time, city.ring_capacity),
    ]
    if city.has_connector:
        links.append((CONNECTOR, "North", "South", city.connector_time, city.connector_capacity))

    paths = _all_routes(links, ORIGIN, {ORIGIN})
    routes = np.zeros((len(links), len(paths)))
    for r, path in enumerate(paths):
        routes[path, r] = 1

    return Network(
        link_names=[link[0] for link in links],
        route_names=[" > ".join(links[e][0] for e in path) for path in paths],
        routes=routes,
        free_time=np.array([link[3] for link in links]),
        capacity=np.array([link[4] for link in links]),
        alpha=city.alpha,
        beta=city.beta,
    )
