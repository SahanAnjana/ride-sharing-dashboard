"""Ride-sharing market: payoffs for the driver fleet and the platform."""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Market:
    demand: float = 1000.0          # ride requests per hour at surge 1.0
    fleet_capacity: float = 1200.0  # rides per hour at full service
    base_fare: float = 10.0
    driver_share: float = 0.60      # share of the surged fare paid to the driver
    pass_through: float = 0.50      # share of the surge passed on to riders
    price_sensitivity: float = 0.40
    ride_cost: float = 2.0
    online_cost: float = 3.0
    unmet_penalty: float = 2.0
    surge_max: float = 2.0
    service_min: float = 0.40


def rider_fare(market, surge):
    return market.base_fare * (1 + market.pass_through * (surge - 1))


def driver_pay(market, surge):
    return market.driver_share * market.base_fare * surge


def ride_requests(market, surge):
    drop = market.price_sensitivity * market.pass_through * (surge - 1)
    return market.demand * np.clip(1 - drop, 0, None)


def stage_game(market, n_service=3, n_surge=3):
    """Payoff matrices R (driver fleet, rows) and C (platform, columns) in $/hour."""
    service = np.linspace(market.service_min, 1.0, n_service)[:, None]
    surge = np.linspace(1.0, market.surge_max, n_surge)[None, :]

    requests = ride_requests(market, surge)
    rides = np.minimum(requests, market.fleet_capacity * service)
    pay = driver_pay(market, surge)

    R = (pay - market.ride_cost) * rides - market.online_cost * market.fleet_capacity * service**2
    C = (rider_fare(market, surge) - pay) * rides - market.unmet_penalty * (requests - rides)

    rows = [f"Service {s:.0%}" for s in service.ravel()]
    cols = [f"Surge {p:.2f}x" for p in surge.ravel()]
    return R, C, rows, cols


def zone_demand(market, n_zones, peak=0.8, spread=0.25):
    """Hourly requests per zone along a corridor, peaking near the city centre."""
    position = np.linspace(0, 1, n_zones)
    weight = np.exp(-((position - peak) / spread) ** 2)
    return market.demand * weight / weight.sum()


def patrol_game(market, n_zones=6, fine=30.0, off_app_share=0.05):
    """Zero-sum game: a driver picks a zone for off-app pickups, the platform patrols one zone.

    Entry [i, j] is the driver's gain: the commission kept in zone i, or minus the fine if i == j.
    """
    commission = (1 - market.driver_share) * market.base_fare
    gain = commission * off_app_share * zone_demand(market, n_zones)
    A = np.tile(gain[:, None], (1, n_zones))
    np.fill_diagonal(A, -fine)

    rows = [f"Pickup zone {z + 1}" for z in range(n_zones)]
    cols = [f"Patrol zone {z + 1}" for z in range(n_zones)]
    return A, rows, cols
