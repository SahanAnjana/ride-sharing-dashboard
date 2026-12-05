"""Module 2A: minmax floors and the feasible, individually rational payoff set."""
import plotly.graph_objects as go
import streamlit as st

from src.dashboard.plots import payoff_table
from src.domain.market import stage_game
from src.solvers.normal_form import pure_nash
from src.solvers.repeated import feasible_set, mixed_minmax, pure_minmax, rational_set


def render(market):
    st.subheader("Module 2A · Payoff geometry and security bounds")
    size = st.radio("Stage game", [3, 4], format_func=lambda n: f"{n} × {n}", horizontal=True, key="2a_size")
    R, C, rows, cols = stage_game(market, size, size)
    nash = pure_nash(R, C)
    st.markdown(payoff_table(R, C, rows, cols, nash), unsafe_allow_html=True)

    m, mu = pure_minmax(R, C), mixed_minmax(R, C)
    a, b, c, d = st.columns(4)
    a.metric("Driver fleet pure minmax m", f"{m[0]:,.0f}")
    b.metric("Driver fleet mixed minmax μ", f"{mu[0]:,.0f}")
    c.metric("Platform pure minmax m", f"{m[1]:,.0f}")
    d.metric("Platform mixed minmax μ", f"{mu[1]:,.0f}")
    st.caption(
        "m_i = min over the opponent's actions of player i's best-reply payoff. "
        "μ_i is the same floor when the opponent may randomise, so μ_i ≤ m_i."
    )

    st.plotly_chart(region_figure(R, C, nash, mu), width="stretch")
    st.caption(
        "Folk Theorem: every payoff in the green region (feasible, and above μ for both players) "
        "is the average payoff of some subgame-perfect equilibrium of the infinitely repeated game "
        "when players are patient enough."
    )


def region_figure(R, C, nash, mu):
    feasible, rational = feasible_set(R, C), rational_set(R, C)
    fig = go.Figure()
    fig.add_scatter(x=list(feasible[:, 0]) + [feasible[0, 0]], y=list(feasible[:, 1]) + [feasible[0, 1]],
                    fill="toself", name="Feasible set V", line_color="#9e9e9e", fillcolor="rgba(158,158,158,0.2)")
    fig.add_scatter(x=list(rational[:, 0]) + [rational[0, 0]], y=list(rational[:, 1]) + [rational[0, 1]],
                    fill="toself", name="Individually rational", line_color="#2e7d32", fillcolor="rgba(76,175,80,0.35)")
    fig.add_scatter(x=R.ravel(), y=C.ravel(), mode="markers", name="Pure profiles", marker=dict(color="black", size=7))
    fig.add_scatter(x=[R[cell] for cell in nash], y=[C[cell] for cell in nash], mode="markers",
                    name="Stage Nash equilibrium", marker=dict(color="#d62728", size=14, symbol="star"))
    fig.add_vline(x=mu[0], line_dash="dash", line_color="#1f77b4", annotation_text="μ driver")
    fig.add_hline(y=mu[1], line_dash="dash", line_color="#d62728", annotation_text="μ platform")
    fig.update_layout(height=520, margin=dict(l=10, r=10, t=10, b=10),
                      xaxis_title="Driver fleet payoff ($/hour)", yaxis_title="Platform payoff ($/hour)")
    return fig
