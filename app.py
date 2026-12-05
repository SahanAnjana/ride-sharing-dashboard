import streamlit as st

from src.dashboard import tab_1a, tab_1b, tab_1c, tab_2a, tab_2b
from src.domain.market import Market

st.set_page_config(page_title="Ride-Sharing Game Theory Lab", layout="wide")
st.title("Ride-Sharing Game Theory Lab")
st.caption("Drivers, riders and a platform: equilibrium, congestion and cooperation in an urban mobility network.")

with st.sidebar:
    st.header("Market")
    market = Market(
        demand=st.slider("Ride requests per hour (D)", 200, 5000, 1000, 100),
        fleet_capacity=st.slider("Fleet capacity, rides per hour (K)", 200, 5000, 1200, 100),
        base_fare=st.slider("Base fare $ (f)", 4.0, 30.0, 10.0, 0.5),
        driver_share=st.slider("Driver's share of the surged fare (w)", 0.30, 0.90, 0.60, 0.05),
        pass_through=st.slider("Surge passed on to riders (θ)", 0.0, 1.0, 0.50, 0.05),
        price_sensitivity=st.slider("Rider price sensitivity (ε)", 0.0, 1.5, 0.40, 0.05),
        ride_cost=st.slider("Driver cost per ride $ (k)", 0.0, 8.0, 2.0, 0.5),
        online_cost=st.slider("Cost of staying online $ (c)", 0.0, 8.0, 3.0, 0.5),
        unmet_penalty=st.slider("Platform loss per unserved request $ (ρ)", 0.0, 8.0, 2.0, 0.5),
        surge_max=st.slider("Highest surge multiplier", 1.5, 3.0, 2.0, 0.25),
    )

one_a, one_b, one_c, two_a, two_b = st.tabs([
    "1A · Normal form",
    "1B · Sequential game",
    "1C · Congestion",
    "2A · Payoff geometry",
    "2B · Trigger strategies",
])
with one_a:
    tab_1a.render(market)
with one_b:
    tab_1b.render(market)
with one_c:
    tab_1c.render()
with two_a:
    tab_2a.render(market)
with two_b:
    tab_2b.render(market)
