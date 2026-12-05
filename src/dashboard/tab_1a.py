"""Module 1A: normal form, IESDS, Nash equilibria, zero-sum LP."""
import numpy as np
import pandas as pd
import streamlit as st

from src.dashboard.plots import DRIVER_COLOR, PLATFORM_COLOR, mix_bars, payoff_graph, payoff_table
from src.domain.market import patrol_game, stage_game
from src.solvers.normal_form import iesds, pure_nash, support_enumeration, zero_sum_lp

GENERAL, ZERO_SUM = "Driver fleet vs platform (general-sum)", "Off-app pickups vs patrol (zero-sum)"


def render(market):
    st.subheader("Module 1A · Normal-form games, IESDS and Nash equilibria")
    game = st.radio("Game", [GENERAL, ZERO_SUM], horizontal=True, key="1a_game")
    if game == GENERAL:
        _general_sum(market)
    else:
        _zero_sum(market)


def _general_sum(market):
    left, right = st.columns(2)
    n_service = left.slider("Service levels (driver fleet)", 3, 6, 3, key="1a_rows")
    n_surge = right.slider("Surge levels (platform)", 3, 6, 3, key="1a_cols")
    R, C, rows, cols = stage_game(market, n_service, n_surge)

    st.caption(
        "Each cell is (driver fleet, platform) profit in $/hour. "
        "u_D = (w·f·p − k)·q − c·K·s²  and  u_P = (f·(1 + θ(p − 1)) − w·f·p)·q − ρ·(Q − q), with q = min(Q, K·s)."
    )

    kept_rows, kept_cols, steps = iesds(R, C)
    nash = pure_nash(R, C)
    st.markdown(payoff_table(R, C, rows, cols, nash, kept_rows, kept_cols), unsafe_allow_html=True)
    st.caption("Underlined: best response. Green: pure Nash equilibrium. Grey: eliminated by IESDS.")

    st.markdown("#### IESDS")
    if steps:
        names = (rows, cols)
        for number, (player, removed, by) in enumerate(steps, start=1):
            who = "Driver fleet" if player == 0 else "Platform"
            st.write(f"{number}. {who}: **{names[player][removed]}** is strictly dominated by {names[player][by]}")
    else:
        st.write("No strategy is strictly dominated.")
    survivors = f"{len(kept_rows)} × {len(kept_cols)}"
    if len(kept_rows) == len(kept_cols) == 1:
        st.success(f"Dominance solvable: {rows[kept_rows[0]]}, {cols[kept_cols[0]]}")
    else:
        st.info(f"Surviving game: {survivors}")

    st.markdown("#### Nash equilibria by support enumeration")
    equilibria = support_enumeration(R, C)
    table = pd.DataFrame(
        [
            {
                "Type": "Pure" if p.max() > 1 - 1e-9 else "Mixed",
                "Driver fleet mix p": _describe(p, rows),
                "Platform mix q": _describe(q, cols),
                "Driver payoff v": round(v),
                "Platform payoff u": round(u),
            }
            for p, q, v, u in equilibria
        ]
    )
    st.dataframe(table, hide_index=True, width="stretch")

    st.markdown("#### Expected payoff graph")
    left, right = st.columns([1, 2])
    viewer = left.radio("Payoffs of", ["Driver fleet", "Platform"], key="1a_viewer")
    if viewer == "Driver fleet":
        payoffs, own, other = R, rows, cols
    else:
        payoffs, own, other = C.T, cols, rows
    mixed_over = left.multiselect("Opponent mixes over (pick 2 or 3)", other, default=other[:2], key=f"1a_mix_{viewer}_{len(other)}")
    if len(mixed_over) in (2, 3):
        chosen = [other.index(name) for name in mixed_over]
        right.plotly_chart(
            payoff_graph(payoffs[:, chosen], own, mixed_over, f"{viewer}: expected payoff of each strategy"),
            width="stretch",
        )
    else:
        right.warning("Pick two strategies for a 2D graph or three for a 3D graph.")


def _zero_sum(market):
    left, right = st.columns(2)
    n_zones = left.slider("City zones", 3, 10, 6, key="1a_zones")
    fine = right.slider("Fine when caught ($)", 5, 100, 30, key="1a_fine")
    A, rows, cols = patrol_game(market, n_zones, fine)

    st.caption(
        "A driver picks one zone for off-app pickups and keeps the platform's commission there; "
        "the platform patrols one zone and fines a driver it catches. Entries are the driver's gain "
        "in $/hour, and the platform's payoff is the negative."
    )
    st.dataframe(pd.DataFrame(A, index=rows, columns=cols).round(1), width="stretch")

    value, x, y = zero_sum_lp(A)
    maximin, minimax = A.min(axis=1).max(), A.max(axis=0).min()
    a, b, c = st.columns(3)
    a.metric("Pure maximin (driver)", f"{maximin:.2f}")
    b.metric("Pure minimax (platform)", f"{minimax:.2f}")
    c.metric("Game value from LP", f"{value:.2f}")
    if np.isclose(maximin, minimax):
        st.success("Maximin equals minimax: the game has a saddle point in pure strategies.")
    else:
        st.info("Maximin < minimax: no pure saddle point, so both sides randomise.")

    left, right = st.columns(2)
    left.plotly_chart(mix_bars(x, rows, "Driver's optimal mix x", DRIVER_COLOR), width="stretch")
    right.plotly_chart(mix_bars(y, cols, "Platform's optimal mix y (LP dual)", PLATFORM_COLOR), width="stretch")

    st.markdown("#### Expected payoff graph")
    support = [cols[j] for j in np.argsort(-y)[:2]]
    mixed_over = st.multiselect("Platform mixes over (pick 2 or 3)", cols, default=sorted(support, key=cols.index), key=f"1a_zs_mix_{n_zones}")
    if len(mixed_over) in (2, 3):
        chosen = [cols.index(name) for name in mixed_over]
        st.plotly_chart(
            payoff_graph(A[:, chosen], rows, mixed_over, "Driver's expected gain from each zone"),
            width="stretch",
        )
    else:
        st.warning("Pick two strategies for a 2D graph or three for a 3D graph.")


def _describe(mix, labels):
    return ", ".join(f"{labels[i]}: {w:.2f}" for i, w in enumerate(mix) if w > 1e-9)
