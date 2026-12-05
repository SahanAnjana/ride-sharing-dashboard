"""Module 1C: selfish routing, social optimum and Price of Anarchy.

routes[e, r] is 1 when route r uses link e. link_cost maps link flows to link costs.
"""
import numpy as np


def balance_routes(routes, demand, link_cost, tol=1e-6, max_rounds=2000):
    """Route flows at which no used route costs more than any other route.

    Flow is moved from the costliest used route to the cheapest one until
    their costs are equal, and this repeats until every used route is level.
    """
    n_routes = routes.shape[1]
    flow = np.full(n_routes, demand / n_routes)

    def route_cost(f):
        return routes.T @ link_cost(routes @ f)

    for _ in range(max_rounds):
        cost = route_cost(flow)
        used = flow > 1e-12 * demand
        slow = int(np.argmax(np.where(used, cost, -np.inf)))
        fast = int(np.argmin(cost))
        if cost[slow] - cost[fast] <= tol * cost[fast]:
            break
        low, high = 0.0, flow[slow]
        for _ in range(40):
            shift = (low + high) / 2
            trial = flow.copy()
            trial[slow] -= shift
            trial[fast] += shift
            cost = route_cost(trial)
            if cost[slow] > cost[fast]:
                low = shift
            else:
                high = shift
        flow[slow] -= high
        flow[fast] += high
    return flow


def total_time(routes, flow, link_time):
    link_flow = routes @ flow
    return float(link_flow @ link_time(link_flow))


def selfish_flow(routes, demand, link_time):
    return balance_routes(routes, demand, link_time)


def optimal_flow(routes, demand, marginal_time):
    """Total time is lowest when every used route has the same marginal total time."""
    return balance_routes(routes, demand, marginal_time)


def price_of_anarchy(routes, demand, link_time, marginal_time):
    """PoA = selfish total time / optimal total time, with both totals."""
    selfish = total_time(routes, selfish_flow(routes, demand, link_time), link_time)
    optimal = total_time(routes, optimal_flow(routes, demand, marginal_time), link_time)
    return selfish / optimal, selfish, optimal
