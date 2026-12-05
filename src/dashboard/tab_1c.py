"""Module 1C: congestion on the road network, Price of Anarchy and Braess's paradox."""
from dataclasses import replace

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from src.domain.network import CONNECTOR, City, build_network
from src.solvers.congestion import optimal_flow, selfish_flow, total_time

DEMANDS = np.arange(200, 5001, 200)


@st.cache_data
def demand_sweep(city):
    """Average travel time (selfish, optimal) at every demand level."""
    network = build_network(city)
    selfish, optimal = [], []
    for demand in DEMANDS:
        selfish.append(total_time(network.routes, selfish_flow(network.routes, demand, network.link_time), network.link_time) / demand)
        optimal.append(total_time(network.routes, optimal_flow(network.routes, demand, network.marginal_time), network.link_time) / demand)
    return np.array(selfish), np.array(optimal)


def render():
    st.subheader("Module 1C · Congestion, selfish routing and the Price of Anarchy")
    st.caption(
        "Vehicles travel from the suburbs to the city centre. Each link takes "
        "t(x) = t₀·(1 + α·(x / c)^β) minutes when x vehicles per hour use it."
    )

    a, b, c = st.columns(3)
    demand = a.slider("Demand (vehicles per hour)", 100, 5000, 2500, 100, key="1c_demand")
    has_connector = a.toggle("Cross-town connector open", True, key="1c_connector")
    city = City(
        narrow_capacity=b.slider("Bridge and tunnel capacity (veh/h)", 400, 3000, 1000, 100, key="1c_narrow"),
        connector_capacity=b.slider("Connector capacity (veh/h)", 500, 6000, 4000, 500, key="1c_conn_cap"),
        alpha=c.slider("Congestion factor α", 0.05, 1.0, 0.15, 0.05, key="1c_alpha"),
        beta=c.slider("Congestion exponent β", 1.0, 5.0, 4.0, 0.5, key="1c_beta"),
        has_connector=has_connector,
    )
    network = build_network(city)

    selfish = selfish_flow(network.routes, demand, network.link_time)
    optimal = optimal_flow(network.routes, demand, network.marginal_time)
    selfish_avg = total_time(network.routes, selfish, network.link_time) / demand
    optimal_avg = total_time(network.routes, optimal, network.link_time) / demand

    a, b, c = st.columns(3)
    a.metric("Selfish equilibrium", f"{selfish_avg:.1f} min per trip")
    b.metric("Social optimum", f"{optimal_avg:.1f} min per trip")
    c.metric("Price of Anarchy", f"{selfish_avg / optimal_avg:.3f}")

    route_time = network.routes.T @ network.link_time(network.routes @ selfish)
    left, right = st.columns(2)
    left.markdown("**Routes**")
    left.dataframe(
        pd.DataFrame({
            "Route": network.route_names,
            "Selfish flow": selfish.round(),
            "Travel time (min)": route_time.round(1),
            "Optimal flow": optimal.round(),
        }),
        hide_index=True, width="stretch",
    )
    left.caption("At the selfish equilibrium every used route takes the same time, so no driver gains by switching.")
    right.plotly_chart(_link_figure(network, selfish, optimal), width="stretch")

    st.markdown("#### Price of Anarchy across demand")
    sweep_selfish, sweep_optimal = demand_sweep(city)
    st.plotly_chart(_poa_figure(sweep_selfish, sweep_optimal, demand), width="stretch")

    st.markdown("#### Braess's paradox: does the connector help?")
    with_link, _ = demand_sweep(replace(city, has_connector=True))
    without_link, _ = demand_sweep(replace(city, has_connector=False))
    st.plotly_chart(_braess_figure(with_link, without_link, demand), width="stretch")
    worse = DEMANDS[with_link > without_link + 0.05]
    if worse.size:
        st.error(
            f"Paradox: between {worse.min()} and {worse.max()} vehicles per hour, opening the "
            f"{CONNECTOR.lower()} makes every selfish driver slower (up to "
            f"{(with_link - without_link).max():.1f} minutes per trip)."
        )
    else:
        st.success("With these settings the connector never slows drivers down.")


def _link_figure(network, selfish, optimal):
    fig = go.Figure()
    fig.add_bar(x=network.link_names, y=network.routes @ selfish, name="Selfish")
    fig.add_bar(x=network.link_names, y=network.routes @ optimal, name="Optimal")
    fig.add_scatter(x=network.link_names, y=network.capacity, name="Capacity", mode="markers",
                    marker=dict(symbol="line-ew-open", size=28, color="black", line_width=2))
    fig.update_layout(title="Link flows (vehicles per hour)", barmode="group", height=380,
                      margin=dict(l=10, r=10, t=50, b=10))
    return fig


def _poa_figure(selfish, optimal, demand):
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_scatter(x=DEMANDS, y=selfish, name="Selfish (min per trip)")
    fig.add_scatter(x=DEMANDS, y=optimal, name="Optimal (min per trip)")
    fig.add_scatter(x=DEMANDS, y=selfish / optimal, name="Price of Anarchy", secondary_y=True,
                    line=dict(color="black", dash="dot"))
    fig.add_vline(x=demand, line_dash="dash", line_color="grey")
    fig.update_layout(height=400, margin=dict(l=10, r=10, t=10, b=10), xaxis_title="Demand (vehicles per hour)")
    fig.update_yaxes(title_text="Average travel time (min)", secondary_y=False)
    fig.update_yaxes(title_text="Price of Anarchy", secondary_y=True)
    return fig


def _braess_figure(with_link, without_link, demand):
    fig = go.Figure()
    fig.add_scatter(x=DEMANDS, y=without_link, name="Connector closed")
    fig.add_scatter(x=DEMANDS, y=with_link, name="Connector open")
    fig.add_vline(x=demand, line_dash="dash", line_color="grey")
    fig.update_layout(height=400, margin=dict(l=10, r=10, t=10, b=10),
                      xaxis_title="Demand (vehicles per hour)", yaxis_title="Selfish travel time (min per trip)")
    return fig
