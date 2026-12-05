# Ride-Sharing Game Theory Lab

An interactive dashboard that models an urban ride-sharing network (drivers, riders, platform) with game theory. CS5824 Game Theory capstone, Phase 1.

## Modules

| Tab | Topic | What it shows |
|---|---|---|
| 1A | Normal form | Driver fleet vs platform payoff matrix (3×3 to 6×6), IESDS, pure and mixed Nash equilibria by support enumeration, a zero-sum patrol game (up to 10×10) solved by linear programming, expected payoff graphs |
| 1B | Sequential game | Surge, accept, ride, route and audit decisions as a game tree with information sets, solved for subgame-perfect equilibrium by generalized backward induction |
| 1C | Congestion | Selfish and socially optimal traffic on a 7-link road network, Price of Anarchy across demand, Braess's paradox |
| 2A | Payoff geometry | Pure and mixed minmax values, feasible set and individually rational region |
| 2B | Trigger strategies | Grim trigger and K-round cycles, augmented stage game, heatmap of the patience threshold δ̄ on a 50×50 grid |

## Setup

Python 3.12.

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Run

```
streamlit run app.py
```

## Test

```
python -m pytest
```

The tests reproduce the worked examples from the lecture slides (attacker/defender game, Quit/Play tree, two-route routing example, prisoner's dilemma thresholds).

## Layout

```
app.py              Streamlit entry point
src/domain/         ride-sharing models: market.py, trip.py, network.py
src/solvers/        algorithms: normal_form.py, extensive_form.py, congestion.py, repeated.py
src/dashboard/      one file per tab, plus shared plots
tests/              one test file per solver
```
