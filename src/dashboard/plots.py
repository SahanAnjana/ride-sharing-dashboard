"""Tables and figures shared by the dashboard tabs."""
import numpy as np
import plotly.graph_objects as go

DRIVER_COLOR, PLATFORM_COLOR = "#1f77b4", "#d62728"


def payoff_table(R, C, rows, cols, nash=(), kept_rows=None, kept_cols=None, highlight=None):
    """HTML bimatrix with best responses underlined and Nash cells shaded."""
    row_best = R >= R.max(axis=0) - 1e-9
    col_best = C >= C.max(axis=1, keepdims=True) - 1e-9
    kept_rows = range(len(rows)) if kept_rows is None else kept_rows
    kept_cols = range(len(cols)) if kept_cols is None else kept_cols

    def cell(i, j):
        r = f"<u>{R[i, j]:,.0f}</u>" if row_best[i, j] else f"{R[i, j]:,.0f}"
        c = f"<u>{C[i, j]:,.0f}</u>" if col_best[i, j] else f"{C[i, j]:,.0f}"
        style = "padding:6px 12px;text-align:center;border:1px solid #ccc;"
        if (i, j) in nash:
            style += "background:#c8e6c9;font-weight:600;"
        if highlight == (i, j):
            style += "outline:3px solid #ff9800;"
        if i not in kept_rows or j not in kept_cols:
            style += "color:#bbb;"
        return f"<td style='{style}'><span style='color:{DRIVER_COLOR}'>{r}</span> , <span style='color:{PLATFORM_COLOR}'>{c}</span></td>"

    head = "".join(f"<th style='padding:6px 12px;border:1px solid #ccc'>{c}</th>" for c in cols)
    body = "".join(
        f"<tr><th style='padding:6px 12px;border:1px solid #ccc'>{rows[i]}</th>"
        + "".join(cell(i, j) for j in range(len(cols)))
        + "</tr>"
        for i in range(len(rows))
    )
    return f"<table style='border-collapse:collapse'><tr><th></th>{head}</tr>{body}</table>"


def payoff_graph(U, own_labels, mix_labels, title):
    """Expected payoff of each own strategy against a mix over two or three opposing strategies.

    U[i, k] is the payoff of own strategy i against the k-th opposing strategy in the mix.
    """
    fig = go.Figure()
    if U.shape[1] == 2:
        weight = np.linspace(0, 1, 201)
        lines = np.outer(U[:, 0], weight) + np.outer(U[:, 1], 1 - weight)
        for label, line in zip(own_labels, lines):
            fig.add_scatter(x=weight, y=line, name=label, mode="lines")
        fig.add_scatter(x=weight, y=lines.max(axis=0), name="Best response", mode="lines",
                        line=dict(color="black", width=4, dash="dot"))
        fig.update_layout(xaxis_title=f"Probability of {mix_labels[0]} (rest on {mix_labels[1]})",
                          yaxis_title="Expected payoff")
    else:
        grid = np.linspace(0, 1, 41)
        w0, w1 = np.meshgrid(grid, grid, indexing="ij")
        w2 = 1 - w0 - w1
        outside = w2 < -1e-9
        for label, payoff in zip(own_labels, U):
            surface = payoff[0] * w0 + payoff[1] * w1 + payoff[2] * w2
            fig.add_surface(x=w0, y=w1, z=np.where(outside, np.nan, surface), name=label,
                            showscale=False, opacity=0.7, showlegend=True)
        fig.update_layout(scene=dict(xaxis_title=f"P({mix_labels[0]})", yaxis_title=f"P({mix_labels[1]})",
                                     zaxis_title="Expected payoff"))
    fig.update_layout(title=title, height=480, margin=dict(l=10, r=10, t=50, b=10))
    return fig


def mix_bars(mix, labels, title, color):
    fig = go.Figure(go.Bar(x=labels, y=mix, marker_color=color))
    fig.update_layout(title=title, yaxis=dict(range=[0, 1], title="Probability"), height=300,
                      margin=dict(l=10, r=10, t=50, b=10))
    return fig
