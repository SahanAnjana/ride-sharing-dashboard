"""Module 2B: grim trigger, K-round cycles and the patience threshold heatmap."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.dashboard.plots import payoff_table
from src.domain.market import stage_game
from src.solvers.normal_form import pure_nash
from src.solvers.repeated import (
    augmented_stage_game,
    cycle_for_target,
    grim_trigger_path,
    min_discount,
    patience_heatmap,
    rational_set,
)


@st.cache_data
def heatmap(R, C, punishment, K):
    return patience_heatmap(R, C, punishment, K)


def render(market):
    st.subheader("Module 2B · Trigger strategies and the patience threshold")
    a, b, c = st.columns(3)
    size = a.radio("Stage game", [3, 4], index=1, format_func=lambda n: f"{n} × {n}", horizontal=True, key="2b_size")
    K = b.slider("Cycle length K (rounds)", 1, 20, 10, key="2b_K")
    R, C, rows, cols = stage_game(market, size, size)

    nash = pure_nash(R, C)
    if not nash:
        st.warning("This stage game has no pure Nash equilibrium to revert to. Adjust the market sliders.")
        return
    punish = c.selectbox("Punishment: revert forever to", nash, format_func=lambda cell: f"{rows[cell[0]]}, {cols[cell[1]]}", key="2b_punish")
    punishment = (float(R[punish]), float(C[punish]))

    st.caption(
        "Grim trigger: follow the agreed cycle; after any deviation play the stage Nash equilibrium forever. "
        "δ̄ is the smallest discount factor at which no one-shot deviation pays in any round of the cycle."
    )

    region = rational_set(R, C)
    if len(region) < 3 or np.ptp(region, axis=0).min() < 1e-6:
        st.warning("The individually rational set has no interior here, so there is nothing to sustain beyond the stage Nash equilibrium.")
        return
    with st.spinner("Computing δ̄ on a 50 × 50 grid of target payoffs"):
        xs, ys, heat = heatmap(R, C, punishment, K)
    fig = go.Figure(go.Heatmap(x=xs, y=ys, z=heat, colorscale="Viridis", zmin=0, zmax=1, colorbar_title="δ̄",
                               hovertemplate="driver %{x:,.0f}<br>platform %{y:,.0f}<br>δ̄ = %{z:.2f}<extra></extra>"))
    fig.add_scatter(x=list(region[:, 0]) + [region[0, 0]], y=list(region[:, 1]) + [region[0, 1]], mode="lines",
                    name="Individually rational set", line=dict(color="#2e7d32", width=2))
    fig.add_scatter(x=[punishment[0]], y=[punishment[1]], mode="markers", name="Punishment (stage Nash)",
                    marker=dict(color="#d62728", size=14, symbol="star"))
    fig.update_layout(height=520, margin=dict(l=10, r=10, t=10, b=10), legend=dict(orientation="h", y=1.08),
                      xaxis_title="Target driver fleet payoff ($/hour)", yaxis_title="Target platform payoff ($/hour)")
    st.plotly_chart(fig, width="stretch")
    st.caption("Blank cells inside the green outline cannot be sustained by reverting to this Nash equilibrium.")

    st.markdown("#### Inspect one target")
    sustainable = np.argwhere(np.isfinite(heat))
    if sustainable.size == 0:
        st.warning("No target is sustainable with these settings.")
        return
    best = sustainable[np.argmax(xs[sustainable[:, 1]] + ys[sustainable[:, 0]])]
    a, b, c = st.columns(3)
    target = (
        a.slider("Target driver fleet payoff", float(xs[0]), float(xs[-1]), float(xs[best[1]]), key=f"2b_tx_{xs[0]:.0f}_{xs[-1]:.0f}"),
        b.slider("Target platform payoff", float(ys[0]), float(ys[-1]), float(ys[best[0]]), key=f"2b_ty_{ys[0]:.0f}_{ys[-1]:.0f}"),
    )
    cycle = cycle_for_target(R, C, target, K)
    if cycle is None:
        st.warning("This target lies outside the feasible set.")
        return
    threshold = min_discount(R, C, cycle, punishment)
    delta = c.slider("Discount factor δ", 0.01, 0.99, 0.90, 0.01, key="2b_delta")

    achieved = (R.ravel()[cycle].mean(), C.ravel()[cycle].mean())
    profiles, counts = np.unique(cycle, return_counts=True)
    schedule = pd.DataFrame({
        "Profile": [f"{rows[i]}, {cols[j]}" for i, j in zip(*np.unravel_index(profiles, R.shape))],
        "Rounds per cycle": counts,
    })
    left, right = st.columns([1, 1])
    left.markdown("**K-round cycle**")
    left.dataframe(schedule, hide_index=True, width="stretch")
    left.write(f"Average payoff of the cycle: driver fleet {achieved[0]:,.0f}, platform {achieved[1]:,.0f}")
    if np.isnan(threshold):
        left.error("No δ sustains this cycle: a player earns less than in the punishment equilibrium.")
    else:
        left.metric("Patience threshold δ̄", f"{threshold:.2f}")

    round_index = 0
    if len(cycle) > 1:
        round_index = right.slider("Round of the cycle", 1, len(cycle), 1, key="2b_round") - 1
    aug_R, aug_C, prescribed = augmented_stage_game(R, C, cycle, punishment, delta, round_index)
    right.markdown(f"**Augmented stage game at δ = {delta:.2f}**: payoff today + δ × present value of what follows")
    right.markdown(payoff_table(aug_R, aug_C, rows, cols, pure_nash(aug_R, aug_C), highlight=prescribed), unsafe_allow_html=True)
    if prescribed in pure_nash(aug_R, aug_C):
        right.success("The prescribed profile (orange outline) is a Nash equilibrium here: nobody deviates.")
    else:
        right.error("The prescribed profile (orange outline) is not a Nash equilibrium here: someone deviates.")

    st.markdown("#### Play path with one deviation")
    a, b = st.columns(2)
    deviator = a.radio("Deviator", [0, 1], format_func=lambda i: ["Driver fleet", "Platform"][i], horizontal=True, key="2b_dev")
    when = b.slider("Deviation round", 1, 30, 5, key="2b_when") - 1
    payoff = (R, C)[deviator]
    follow = [payoff[cell] for cell in grim_trigger_path(R, C, cycle, punish, 40)]
    deviate = [payoff[cell] for cell in grim_trigger_path(R, C, cycle, punish, 40, deviator, when)]
    discount = delta ** np.arange(40)
    fig = go.Figure()
    fig.add_scatter(y=follow, name="Follow the cycle", mode="lines+markers")
    fig.add_scatter(y=deviate, name="Deviate once, then punished", mode="lines+markers")
    fig.update_layout(height=360, margin=dict(l=10, r=10, t=10, b=10), xaxis_title="Round", yaxis_title="Stage payoff ($/hour)")
    st.plotly_chart(fig, width="stretch")
    gain = float(np.sum(discount[when:] * (np.array(deviate) - np.array(follow))[when:]))
    st.write(
        f"Discounted over these 40 rounds at δ = {delta:.2f}, deviating in round {when + 1} changes the "
        f"deviator's payoff by **{gain:+,.0f}**."
    )
