import numpy as np
import pytest

from src.domain.market import Market, stage_game
from src.solvers.normal_form import pure_nash
from src.solvers.repeated import (
    augmented_stage_game,
    cycle_for_target,
    feasible_set,
    grim_trigger_path,
    min_discount,
    mixed_minmax,
    patience_heatmap,
    pure_minmax,
    rational_set,
)

# Week 5-6 prisoner's dilemma: (C,C)=5,5  (C,D)=0,6  (D,C)=6,0  (D,D)=1,1
R = np.array([[5.0, 0.0], [6.0, 1.0]])
C = R.T.copy()
DEFECT = (1.0, 1.0)
PENNIES = np.array([[1.0, -1.0], [-1.0, 1.0]])
FINE_GRID = np.linspace(0.001, 0.999, 999)


def test_minmax_prisoners_dilemma():
    assert pure_minmax(R, C) == (1, 1)
    assert mixed_minmax(R, C) == pytest.approx((1, 1))


def test_minmax_matching_pennies():
    assert pure_minmax(PENNIES, -PENNIES) == (1, 1)
    assert mixed_minmax(PENNIES, -PENNIES) == pytest.approx((0, 0), abs=1e-9)


def test_feasible_and_rational_sets():
    assert sorted(map(tuple, feasible_set(R, C))) == [(0, 6), (1, 1), (5, 5), (6, 0)]
    corners = sorted(map(tuple, rational_set(R, C).round(6)))
    assert corners == [(1, 1), (1, 5.8), (5, 5), (5.8, 1)]


def test_grim_trigger_threshold_is_one_fifth():
    always_cooperate = np.array([0])
    assert min_discount(R, C, always_cooperate, DEFECT, FINE_GRID) == pytest.approx(0.2, abs=1e-3)


def test_four_round_cycle_from_week6():
    cycle = cycle_for_target(R, C, (2, 2), K=4)
    assert list(cycle) == [0, 3, 3, 3]
    assert min_discount(R, C, cycle, DEFECT, FINE_GRID) == pytest.approx(0.2**0.25, abs=1e-3)


def test_augmented_stage_game_matches_week6():
    delta = 0.5
    aug_R, aug_C, prescribed = augmented_stage_game(R, C, np.array([0]), DEFECT, delta)
    v_c, v_d = 5 / (1 - delta), 1 / (1 - delta)
    assert prescribed == (0, 0)
    assert np.allclose(aug_R, [[5 + delta * v_c, delta * v_d], [6 + delta * v_d, 1 + delta * v_d]])
    assert np.allclose(aug_C, aug_R.T)
    assert (0, 0) in pure_nash(aug_R, aug_C)


def test_cooperation_fails_below_the_threshold():
    aug_R, aug_C, _ = augmented_stage_game(R, C, np.array([0]), DEFECT, 0.1)
    assert (0, 0) not in pure_nash(aug_R, aug_C)


def test_grim_trigger_punishes_forever_after_a_deviation():
    path = grim_trigger_path(R, C, np.array([0]), (1, 1), rounds=5, deviator=0, deviation_round=2)
    assert path == [(0, 0), (0, 0), (1, 0), (1, 1), (1, 1)]


def test_heatmap_grid_on_the_ride_sharing_game():
    stage_R, stage_C, _, _ = stage_game(Market(), 4, 4)
    nash = pure_nash(stage_R, stage_C)[0]
    xs, ys, heat = patience_heatmap(stage_R, stage_C, (stage_R[nash], stage_C[nash]), K=12)
    assert heat.shape == (50, 50)
    sustainable = heat[np.isfinite(heat)]
    assert sustainable.size > 100
    assert sustainable.min() > 0 and sustainable.max() < 1
