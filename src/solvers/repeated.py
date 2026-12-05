"""Module 2: minmax values, the feasible payoff set, trigger strategies and patience thresholds."""
import numpy as np
from scipy.optimize import linprog
from scipy.spatial import ConvexHull

from src.solvers.normal_form import zero_sum_lp


def pure_minmax(R, C):
    """m_i: the lowest best-reply payoff the opponent can force with a pure action."""
    return float(R.max(axis=0).min()), float(C.max(axis=1).min())


def mixed_minmax(R, C):
    """mu_i: the same floor when the opponent may randomise (value of a zero-sum game)."""
    return zero_sum_lp(R)[0], zero_sum_lp(C.T)[0]


def feasible_set(R, C):
    """Corners of V, the convex hull of the pure-profile payoff pairs, counter-clockwise."""
    points = np.column_stack([R.ravel(), C.ravel()])
    return points[ConvexHull(points).vertices]


def clip_above(polygon, axis, floor):
    """Part of a convex polygon where coordinate `axis` is at least `floor`."""
    kept = []
    for a, b in zip(polygon, np.roll(polygon, -1, axis=0)):
        if a[axis] >= floor:
            kept.append(a)
        if (a[axis] - floor) * (b[axis] - floor) < 0:
            kept.append(a + (floor - a[axis]) / (b[axis] - a[axis]) * (b - a))
    return np.array(kept)


def rational_set(R, C):
    """Feasible payoffs with v_i >= mu_i for both players."""
    mu = mixed_minmax(R, C)
    return clip_above(clip_above(feasible_set(R, C), 0, mu[0]), 1, mu[1])


def contains(polygon, point):
    edges = np.roll(polygon, -1, axis=0) - polygon
    to_point = point - polygon
    return bool(np.all(edges[:, 0] * to_point[:, 1] - edges[:, 1] * to_point[:, 0] >= -1e-9))


def deviation_payoffs(R, C):
    """Best one-shot deviation payoff of each player at every action profile."""
    return np.broadcast_to(R.max(axis=0), R.shape), np.broadcast_to(C.max(axis=1, keepdims=True), C.shape)


def cycle_for_target(R, C, target, K):
    """K-round cycle of pure profiles whose average payoff is close to the target.

    The target is written as a weighted average of pure profiles (preferring
    profiles with little to gain from deviating) and the weights are rounded
    to multiples of 1/K. Returns the profiles as flat indices into R.
    """
    best_R, best_C = deviation_payoffs(R, C)
    temptation = np.maximum(best_R - R, best_C - C).ravel()
    result = linprog(
        c=temptation,
        A_eq=np.vstack([R.ravel(), C.ravel(), np.ones(R.size)]),
        b_eq=[target[0], target[1], 1.0],
        bounds=(0, 1),
        method="highs",
    )
    if not result.success:
        return None
    rounds = np.floor(result.x * K).astype(int)
    leftover = result.x * K - rounds
    rounds[np.argsort(-leftover)[: K - rounds.sum()]] += 1
    return np.repeat(np.arange(R.size), rounds)


def cycle_values(payoffs, delta):
    """Present value of following the cycle, starting from each of its rounds."""
    K = len(payoffs)
    order = (np.arange(K)[:, None] + np.arange(K)[None, :]) % K
    one_cycle = payoffs[order] @ np.power.outer(delta, np.arange(K)).T
    return one_cycle / (1 - np.power(delta, K))


def min_discount(R, C, cycle, punishment, deltas=np.linspace(0.01, 0.99, 99)):
    """Smallest delta from which no one-shot deviation from the cycle pays, or nan.

    Following the cycle must be worth at least deviating once and then
    receiving the punishment payoff forever, for both players in every round.
    """
    best_R, best_C = deviation_payoffs(R, C)
    sustained = np.ones(len(deltas), dtype=bool)
    for payoff, best, punished in ((R, best_R, punishment[0]), (C, best_C, punishment[1])):
        follow = cycle_values(payoff.ravel()[cycle], deltas)
        deviate = best.ravel()[cycle][:, None] + deltas * punished / (1 - deltas)
        sustained &= np.all(follow >= deviate - 1e-9, axis=0)
    holds_from_here = np.flip(np.logical_and.accumulate(np.flip(sustained)))
    return float(deltas[np.argmax(holds_from_here)]) if holds_from_here.any() else float("nan")


def patience_heatmap(R, C, punishment, K, size=50):
    """delta-bar over a size x size grid of target payoffs covering the rational set."""
    region = rational_set(R, C)
    xs = np.linspace(region[:, 0].min(), region[:, 0].max(), size)
    ys = np.linspace(region[:, 1].min(), region[:, 1].max(), size)
    heat = np.full((size, size), np.nan)
    for row, y in enumerate(ys):
        for col, x in enumerate(xs):
            beats_punishment = x >= punishment[0] and y >= punishment[1]
            if beats_punishment and contains(region, np.array([x, y])):
                cycle = cycle_for_target(R, C, (x, y), K)
                if cycle is not None:
                    heat[row, col] = min_discount(R, C, cycle, punishment)
    return xs, ys, heat


def augmented_stage_game(R, C, cycle, punishment, delta, round_index=0):
    """Stage game with each payoff replaced by u_i(a) + delta * PV_i(continuation).

    Playing the profile the cycle prescribes continues the cycle; any other
    profile triggers the punishment payoff forever.
    """
    prescribed = np.unravel_index(cycle[round_index], R.shape)
    next_round = (round_index + 1) % len(cycle)
    augmented = []
    for payoff, punished in ((R, punishment[0]), (C, punishment[1])):
        matrix = payoff + delta * punished / (1 - delta)
        follow = cycle_values(payoff.ravel()[cycle], delta)[next_round]
        matrix[prescribed] = payoff[prescribed] + delta * follow
        augmented.append(matrix)
    return augmented[0], augmented[1], prescribed


def grim_trigger_path(R, C, cycle, punish_profile, rounds, deviator=None, deviation_round=None):
    """Action profiles played under grim trigger, with an optional one-shot deviation."""
    best_row, best_col = R.argmax(axis=0), C.argmax(axis=1)
    path, punishing = [], False
    for t in range(rounds):
        row, col = punish_profile if punishing else np.unravel_index(cycle[t % len(cycle)], R.shape)
        if t == deviation_round and not punishing:
            if deviator == 0:
                row = best_row[col]
            else:
                col = best_col[row]
            punishing = True
        path.append((int(row), int(col)))
    return path
