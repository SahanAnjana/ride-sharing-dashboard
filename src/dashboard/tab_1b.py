"""Module 1B: the ride-request game tree and its subgame-perfect equilibria."""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.domain.trip import PLAYERS, Trip, build_trip_tree
from src.solvers.extensive_form import information_sets, solve_spne, subgame_roots, terminals, walk

PLAYER_COLORS = {"Platform": "#d62728", "Driver": "#1f77b4", "Rider": "#2ca02c"}


def render(market):
    st.subheader("Module 1B · Sequential game and subgame-perfect equilibrium")
    st.caption(
        "The platform posts a surge, the driver accepts or rejects, the rider rides or exits. "
        "On a matched trip the driver takes the direct route or pads the fare with a detour, "
        "while the platform audits or trusts without seeing the route."
    )

    a, b, c, d = st.columns(4)
    trip = Trip(
        rider_value=a.slider("Rider's value of the trip ($)", 8.0, 30.0, 16.0, 0.5, key="1b_value"),
        driver_outside=a.slider("Driver's outside option ($)", 0.0, 12.0, 5.0, 0.5, key="1b_outside"),
        padding_rate=b.slider("Detour fare padding (share of pay)", 0.0, 1.0, 0.30, 0.05, key="1b_padding"),
        detour_delay=b.slider("Rider's delay cost of a detour ($)", 0.0, 6.0, 2.0, 0.5, key="1b_delay"),
        audit_cost=c.slider("Audit cost ($)", 0.0, 6.0, 1.0, 0.25, key="1b_audit"),
        fine=c.slider("Fine for a caught detour ($)", 0.0, 20.0, 6.0, 0.5, key="1b_fine"),
        reputation_loss=d.slider("Platform loss from a missed detour ($)", 0.0, 12.0, 4.0, 0.5, key="1b_rep"),
        n_surge=d.slider("Surge levels", 3, 5, 3, key="1b_surge"),
    )

    tree = build_trip_tree(market, trip)
    shared = {name: members for name, members in information_sets(tree).items() if len(members) > 1}
    roots = subgame_roots(tree)
    solutions = solve_spne(tree, PLAYERS)

    a, b, c, d = st.columns(4)
    a.metric("Terminal nodes", len(terminals(tree)))
    b.metric("Imperfect-information sets", len(shared))
    c.metric("Subgames", len(roots))
    d.metric("SPNE found", len(solutions))

    choice = 0
    if len(solutions) > 1:
        st.info("Some subgame has several Nash equilibria, so each one is folded up into its own SPNE.")
        choice = st.selectbox("Show SPNE", range(len(solutions)), format_func=lambda k: f"SPNE {k + 1}", key="1b_choice")
    strategy, value = solutions[choice]

    a, b, c = st.columns(3)
    for column, player, payoff in zip((a, b, c), PLAYERS, value):
        column.metric(f"{player} equilibrium payoff", f"${payoff:.2f}")

    st.plotly_chart(_tree_figure(tree, strategy), width="stretch")
    st.caption(
        "Thick branches are played with positive probability in the SPNE (probabilities shown when mixed). "
        "Dashed lines join nodes in the same information set. Leaf labels are (Platform, Driver, Rider) payoffs."
    )

    st.markdown("#### Equilibrium play at every information set, deepest first")
    depth_of = {node.infoset: depth for node, depth in walk(tree) if node.children}
    play = [
        {
            "Stage": depth_of[name] + 1,
            "Information set": name,
            "Player": members[0].player,
            "Nodes in set": len(members),
            "Equilibrium play": ", ".join(f"{a}: {p:.2f}" for a, p in strategy[name].items() if p > 0),
        }
        for name, members in information_sets(tree).items()
    ]
    st.dataframe(pd.DataFrame(play).sort_values("Stage", ascending=False), hide_index=True, width="stretch")


def _layout(root):
    """Leaves spread evenly left to right, each parent centred over its children."""
    position, next_leaf = {}, [0]

    def place(node, depth):
        if not node.children:
            x = next_leaf[0]
            next_leaf[0] += 1
        else:
            xs = [place(child, depth + 1) for child in node.children.values()]
            x = sum(xs) / len(xs)
        position[id(node)] = (x, -depth)
        return x

    place(root, 0)
    return position


def _tree_figure(root, strategy):
    position = _layout(root)
    fig = go.Figure()

    for node, _ in walk(root):
        x0, y0 = position[id(node)]
        for action, child in node.children.items():
            x1, y1 = position[id(child)]
            chance = strategy[node.infoset][action]
            fig.add_scatter(x=[x0, x1], y=[y0, y1], mode="lines", hoverinfo="skip", showlegend=False,
                            line=dict(color="#222" if chance > 0 else "#bbb", width=4 if chance > 0 else 1))
            label = action if chance in (0, 1) else f"{action} ({chance:.2f})"
            fig.add_annotation(x=(x0 + x1) / 2, y=(y0 + y1) / 2, text=label, showarrow=False,
                               font=dict(size=10), bgcolor="rgba(255,255,255,0.8)")

    for members in information_sets(root).values():
        if len(members) > 1:
            xs, ys = zip(*(position[id(node)] for node in members))
            fig.add_scatter(x=xs, y=ys, mode="lines", hoverinfo="skip", showlegend=False,
                            line=dict(color="#ff7f0e", dash="dash", width=2))

    for player, color in PLAYER_COLORS.items():
        nodes = [node for node, _ in walk(root) if node.player == player]
        xs, ys = zip(*(position[id(node)] for node in nodes))
        fig.add_scatter(x=xs, y=ys, mode="markers+text", name=player, text=[player[0]] * len(nodes),
                        textfont=dict(color="white", size=11), hovertext=[node.name for node in nodes],
                        hoverinfo="text", marker=dict(size=24, color=color))

    for leaf in terminals(root):
        x, y = position[id(leaf)]
        text = "<br>".join(f"{v:.1f}" for v in leaf.payoffs)
        fig.add_annotation(x=x, y=y - 0.12, text=text, showarrow=False, yanchor="top", font=dict(size=10))

    fig.update_layout(height=640, margin=dict(l=10, r=10, t=10, b=70), plot_bgcolor="white",
                      xaxis=dict(visible=False), yaxis=dict(visible=False, range=[-4.9, 0.3]),
                      legend=dict(orientation="h", y=1.05))
    return fig
