from dataclasses import replace

import numpy as np
import pytest

from src.domain.network import City, build_network
from src.solvers.congestion import price_of_anarchy, selfish_flow, total_time


def test_two_route_example_from_week3():
    """Highway always takes 1 hour, the bridge takes x hours for a share x of drivers."""
    routes = np.eye(2)
    poa, selfish, optimal = price_of_anarchy(
        routes, 1.0, lambda x: np.array([1.0, x[1]]), lambda x: np.array([1.0, 2 * x[1]])
    )
    assert selfish == pytest.approx(1.0, abs=1e-4)
    assert optimal == pytest.approx(0.75, abs=1e-4)
    assert poa == pytest.approx(4 / 3, abs=1e-4)


def test_classic_braess_paradox():
    def link_time(x):
        return np.array([x[0] / 100, 45.0, 45.0, x[3] / 100, 0.0][: len(x)])

    # links: start-A, A-end, start-B, B-end, A-B shortcut
    with_shortcut = np.array([[1, 0, 1], [1, 0, 0], [0, 1, 0], [0, 1, 1], [0, 0, 1]], dtype=float)
    without = with_shortcut[:4, :2]

    before = total_time(without, selfish_flow(without, 4000, link_time), link_time) / 4000
    after = total_time(with_shortcut, selfish_flow(with_shortcut, 4000, link_time), link_time) / 4000
    assert before == pytest.approx(65, abs=1e-3)
    assert after == pytest.approx(80, abs=1e-3)


def test_city_network_scale():
    network = build_network(City())
    assert 6 <= len(network.link_names) <= 20
    assert network.routes.shape == (7, 4)


def test_used_routes_take_equal_time_at_equilibrium():
    network = build_network(City())
    flow = selfish_flow(network.routes, 3000, network.link_time)
    time = network.routes.T @ network.link_time(network.routes @ flow)
    assert flow.sum() == pytest.approx(3000)
    assert np.ptp(time[flow > 1]) < 1e-3
    assert np.all(time >= time[flow > 1].min() - 1e-3)


@pytest.mark.parametrize("demand", [500, 2500, 5000])
def test_price_of_anarchy_is_at_least_one(demand):
    network = build_network(City())
    poa, _, _ = price_of_anarchy(network.routes, demand, network.link_time, network.marginal_time)
    assert poa >= 1 - 1e-6


def test_connector_makes_everyone_slower_at_default_settings():
    city = City()
    travel = {}
    for has_connector in (True, False):
        network = build_network(replace(city, has_connector=has_connector))
        flow = selfish_flow(network.routes, 2500, network.link_time)
        travel[has_connector] = total_time(network.routes, flow, network.link_time) / 2500
    assert travel[True] > travel[False] + 1
