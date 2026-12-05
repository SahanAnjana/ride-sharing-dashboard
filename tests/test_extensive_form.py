import numpy as np
import pytest

from src.domain.market import Market
from src.domain.trip import PLAYERS, Trip, build_trip_tree
from src.solvers.extensive_form import Node, information_sets, solve_spne, subgame_roots, terminals


def quit_or_play():
    """Week 5 example: P1 quits for 2 or enters a simultaneous-move game."""
    root = Node("P1 start", "P1")
    root.add("Quit", Node("quit", payoffs=np.array([2.0, 0.0])))
    game = root.add("Play", Node("P1 inside", "P1"))
    cells = {("U", "L"): (4, 1), ("U", "R"): (0, 0), ("D", "L"): (0, 0), ("D", "R"): (1, 4)}
    for row in ("U", "D"):
        p2 = game.add(row, Node(f"P2 after {row}", "P2", infoset="P2"))
        for col in ("L", "R"):
            p2.add(col, Node(row + col, payoffs=np.array(cells[(row, col)], dtype=float)))
    return root


def test_subgame_roots_skip_shared_information_sets():
    assert [node.name for node in subgame_roots(quit_or_play())] == ["P1 inside", "P1 start"]


def test_week5_example_folds_every_subgame_equilibrium():
    solutions = solve_spne(quit_or_play(), ["P1", "P2"])
    assert len(solutions) == 3

    mixed = [s for s, _ in solutions if 0 < s["P2"]["L"] < 1]
    assert len(mixed) == 1
    assert mixed[0]["P2"]["L"] == pytest.approx(1 / 5)
    assert mixed[0]["P1 inside"]["U"] == pytest.approx(4 / 5)
    assert mixed[0]["P1 start"]["Quit"] == 1

    plays = [value for s, value in solutions if s["P1 start"]["Play"] == 1]
    assert len(plays) == 1 and np.allclose(plays[0], [4, 1])


def test_trip_tree_meets_the_required_scale():
    tree = build_trip_tree(Market(), Trip())
    shared = [members for members in information_sets(tree).values() if len(members) > 1]
    assert len(terminals(tree)) >= 10
    assert len(shared) >= 2


def test_audit_subgame_mixes_as_derived_by_hand():
    market, trip = Market(), Trip()
    [(strategy, value)] = solve_spne(build_trip_tree(market, trip), PLAYERS)
    detour = trip.audit_cost / (trip.reputation_loss + trip.fine)
    assert strategy["Route @ 1.50x"]["Detour"] == pytest.approx(detour)
    assert strategy["Platform"]["Surge 1.50x"] == 1
    assert value[0] == pytest.approx(3.5 - detour * trip.reputation_loss)
