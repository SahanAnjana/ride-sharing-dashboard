import numpy as np
import pytest

from src.domain.market import Market, patrol_game, stage_game
from src.solvers.normal_form import iesds, pure_nash, support_enumeration, zero_sum_lp

PRISONERS_R = np.array([[5.0, 0.0], [6.0, 1.0]])
PENNIES = np.array([[1.0, -1.0], [-1.0, 1.0]])

# Week 3 support-enumeration example
WEEK3_R = np.array([[4.0, 1, 2], [1, 5, 0], [2, 0, 3]])
WEEK3_C = np.array([[2.0, 3, 1], [4, 1, 2], [0, 2, 5]])

# Week 2 attacker/defender game, original and tweaked
ATTACK = np.array([[1.0, 3, 9], [6, 4, 5], [7, 2, 3]])
ATTACK_TWEAKED = np.array([[1.0, 6, 9], [6, 4, 5], [7, 2, 3]])


def test_iesds_solves_prisoners_dilemma():
    rows, cols, steps = iesds(PRISONERS_R, PRISONERS_R.T)
    assert (rows, cols) == ([1], [1])
    assert len(steps) == 2


def test_iesds_keeps_everything_in_matching_pennies():
    rows, cols, steps = iesds(PENNIES, -PENNIES)
    assert (rows, cols, steps) == ([0, 1], [0, 1], [])


def test_pure_nash_week3_example():
    assert pure_nash(WEEK3_R, WEEK3_C) == [(2, 2)]


def test_matching_pennies_has_only_the_mixed_equilibrium():
    assert pure_nash(PENNIES, -PENNIES) == []
    [(p, q, v, u)] = support_enumeration(PENNIES, -PENNIES)
    assert np.allclose(p, [0.5, 0.5]) and np.allclose(q, [0.5, 0.5])
    assert v == pytest.approx(0) and u == pytest.approx(0)


def test_support_enumeration_equilibria_have_no_profitable_deviation():
    equilibria = support_enumeration(WEEK3_R, WEEK3_C)
    assert len(equilibria) == 3
    for p, q, v, u in equilibria:
        assert np.all(WEEK3_R @ q <= v + 1e-9)
        assert np.all(p @ WEEK3_C <= u + 1e-9)


def test_week3_rejects_support_TM_MR():
    for p, q, _, _ in support_enumeration(WEEK3_R, WEEK3_C):
        assert not (p[2] == 0 and q[0] == 0 and p[0] > 0 and p[1] > 0)


def test_zero_sum_saddle_point():
    value, x, y = zero_sum_lp(ATTACK)
    assert value == pytest.approx(4)
    assert np.allclose(x, [0, 1, 0]) and np.allclose(y, [0, 1, 0])


def test_zero_sum_mixed_solution():
    value, x, y = zero_sum_lp(ATTACK_TWEAKED)
    assert value == pytest.approx(32 / 7)
    assert np.allclose(x, [2 / 7, 5 / 7, 0]) and np.allclose(y, [2 / 7, 5 / 7, 0])


def test_zero_sum_lp_handles_10_by_10():
    A, _, _ = patrol_game(Market(), 10)
    value, x, y = zero_sum_lp(A)
    assert x.sum() == pytest.approx(1) and y.sum() == pytest.approx(1)
    assert (x @ A).min() == pytest.approx(value) and (A @ y).max() == pytest.approx(value)


@pytest.mark.parametrize("size", [3, 4, 5, 6])
def test_stage_game_sizes(size):
    R, C, rows, cols = stage_game(Market(), size, size)
    assert R.shape == C.shape == (size, size)
    assert pure_nash(R, C)
