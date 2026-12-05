"""Module 1A: IESDS, Nash equilibria of bimatrix games, zero-sum LP.

R[i, j] is the row player's payoff and C[i, j] the column player's.
"""
from itertools import combinations

import numpy as np
from scipy.optimize import linprog

TOL = 1e-9


def _dominated(U, k):
    """Index of a row of U that strictly dominates row k, or None."""
    for other in range(len(U)):
        if other != k and np.all(U[other] > U[k] + TOL):
            return other
    return None


def iesds(R, C):
    """Iterated elimination of strictly dominated pure strategies.

    Returns the surviving rows, surviving columns, and the elimination steps
    as (player, removed, dominated_by) with player 0 = row, 1 = column.
    """
    rows, cols = list(range(R.shape[0])), list(range(R.shape[1]))
    steps = []
    removed = True
    while removed:
        removed = False
        for player, own, payoff in ((0, rows, R[np.ix_(rows, cols)]), (1, cols, C[np.ix_(rows, cols)].T)):
            for k in range(len(own)):
                by = _dominated(payoff, k)
                if by is not None:
                    steps.append((player, own[k], own[by]))
                    own.pop(k)
                    removed = True
                    break
            if removed:
                break
    return rows, cols, steps


def best_responses(R, C):
    """Masks of the row player's and the column player's best responses."""
    return R >= R.max(axis=0) - TOL, C >= C.max(axis=1, keepdims=True) - TOL


def pure_nash(R, C):
    row_best, col_best = best_responses(R, C)
    return [(int(i), int(j)) for i, j in np.argwhere(row_best & col_best)]


def _indifferent_mix(U):
    """Mix z and value v with U z = v for every row and sum(z) = 1, or None."""
    k = len(U)
    system = np.block([[U, -np.ones((k, 1))], [np.ones((1, k)), np.zeros((1, 1))]])
    try:
        solution = np.linalg.solve(system, np.append(np.zeros(k), 1.0))
    except np.linalg.LinAlgError:
        return None
    return solution[:k], solution[k]


def support_enumeration(R, C):
    """All Nash equilibria with equal-sized supports, as (p, q, v, u)."""
    m, n = R.shape
    slack = 1e-7 * max(1.0, np.abs(R).max(), np.abs(C).max())
    equilibria = []
    for size in range(1, min(m, n) + 1):
        for rows in combinations(range(m), size):
            for cols in combinations(range(n), size):
                sub = np.ix_(rows, cols)
                row_mix = _indifferent_mix(C[sub].T)   # p makes the column player indifferent
                col_mix = _indifferent_mix(R[sub])     # q makes the row player indifferent
                if row_mix is None or col_mix is None:
                    continue
                (p_s, u), (q_s, v) = row_mix, col_mix
                if p_s.min() < -TOL or q_s.min() < -TOL:
                    continue
                p, q = np.zeros(m), np.zeros(n)
                p[list(rows)], q[list(cols)] = p_s, q_s
                stable = np.all(R @ q <= v + slack) and np.all(p @ C <= u + slack)
                is_new = not any(np.allclose(p, e[0]) and np.allclose(q, e[1]) for e in equilibria)
                if stable and is_new:
                    equilibria.append((p, q, float(v), float(u)))
    return equilibria


def zero_sum_lp(A):
    """Value and optimal mixes (x, y) of a zero-sum game; A holds the row player's payoffs."""
    m, n = A.shape
    # maximise v subject to sum_i x_i A[i, j] >= v for every column j
    result = linprog(
        c=np.append(np.zeros(m), -1.0),
        A_ub=np.hstack([-A.T, np.ones((n, 1))]),
        b_ub=np.zeros(n),
        A_eq=np.append(np.ones(m), 0.0)[None, :],
        b_eq=[1.0],
        bounds=[(0, None)] * m + [(None, None)],
        method="highs",
    )
    x = result.x[:m]
    y = -result.ineqlin.marginals   # the column player's mix is the dual solution
    return float(result.x[m]), x, y / y.sum()
