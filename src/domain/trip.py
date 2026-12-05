"""Sequential ride-request game for one trip."""
from dataclasses import dataclass

import numpy as np

from src.domain.market import driver_pay, rider_fare
from src.solvers.extensive_form import Node

PLAYERS = ["Platform", "Driver", "Rider"]


@dataclass(frozen=True)
class Trip:
    rider_value: float = 16.0
    driver_outside: float = 5.0     # what the driver earns elsewhere after rejecting
    deadhead_cost: float = 1.5      # driver's loss when the rider walks away
    padding_rate: float = 0.30      # extra pay from a detour, as a share of driver pay
    detour_delay: float = 2.0       # rider's time loss from a detour
    audit_cost: float = 1.0
    fine: float = 6.0
    reputation_loss: float = 4.0    # platform's loss from an unaudited detour
    n_surge: int = 3


def build_trip_tree(market, trip):
    """Platform posts a surge; the driver accepts or rejects; the rider rides or exits;
    then the driver picks a route while the platform, not seeing it, audits or trusts.

    Payoffs are ordered (Platform, Driver, Rider), in $ per trip.
    """
    root = Node("Platform", "Platform")
    for surge in np.linspace(1.0, market.surge_max, trip.n_surge):
        tag = f"{surge:.2f}x"
        fare, pay = rider_fare(market, surge), driver_pay(market, surge)
        margin = fare - pay
        padding = trip.padding_rate * pay

        driver = root.add(f"Surge {tag}", Node(f"Driver @ {tag}", "Driver"))
        driver.add("Reject", Node(f"Rejected @ {tag}", payoffs=np.array([-market.unmet_penalty, trip.driver_outside, 0.0])))
        rider = driver.add("Accept", Node(f"Rider @ {tag}", "Rider"))
        rider.add("Exit", Node(f"Exit @ {tag}", payoffs=np.array([0.0, -trip.deadhead_cost, 0.0])))
        route = rider.add("Ride", Node(f"Route @ {tag}", "Driver"))

        base = np.array([margin, pay - market.ride_cost, trip.rider_value - fare])
        outcomes = {
            ("Direct", "Trust"): base,
            ("Direct", "Audit"): base + [-trip.audit_cost, 0, 0],
            ("Detour", "Trust"): base + [-trip.reputation_loss, padding, -padding - trip.detour_delay],
            ("Detour", "Audit"): base + [trip.fine - trip.audit_cost, -trip.fine, -trip.detour_delay],
        }
        for path in ("Direct", "Detour"):
            audit = route.add(path, Node(f"Audit @ {tag} after {path}", "Platform", infoset=f"Audit @ {tag}"))
            for check in ("Trust", "Audit"):
                audit.add(check, Node(f"{path}/{check} @ {tag}", payoffs=outcomes[(path, check)]))
    return root
