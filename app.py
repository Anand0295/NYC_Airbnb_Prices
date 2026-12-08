"""Streamlit explorer & price estimator for NYC Airbnb Open Data."""

import pickle

import pandas as pd
import streamlit as st

st.set_page_config(page_title="NYC Airbnb Prices", layout="wide")


@st.cache_data
def load_data() -> pd.DataFrame:
    return pd.read_csv("cleaned_airbnb.csv")


@st.cache_resource
def load_bundle() -> dict:
    with open("airbnb_price_model.pkl", "rb") as f:
        return pickle.load(f)


df = load_data()
bundle = load_bundle()
pipeline = bundle["pipeline"]

with st.sidebar:
    st.title("NYC Airbnb Prices")
    st.write(
        "Explore 48,000+ listings across New York City boroughs, map coordinates, "
        "and estimate nightly rates from location and room details."
    )
    boroughs = st.multiselect(
        "Filter Boroughs",
        options=sorted(df["neighbourhood_group"].unique()),
        default=sorted(df["neighbourhood_group"].unique()),
    )
    room_types = st.multiselect(
        "Filter Room Types",
        options=sorted(df["room_type"].unique()),
        default=sorted(df["room_type"].unique()),
    )
    max_price = st.slider("Max Nightly Price ($)", min_value=50, max_value=1000, value=500, step=25)
    st.info(f"Model Test MAE: ${bundle['mae']:.2f}/night | R2: {bundle['r2']:.3f}")

filtered = df[
    df["neighbourhood_group"].isin(boroughs)
    & df["room_type"].isin(room_types)
    & (df["price"] <= max_price)
]

st.title("NYC Airbnb Location & Price Analysis")
m1, m2, m3, m4 = st.columns(4)
m1.metric("Visible Listings", f"{len(filtered):,}")
m2.metric("Median Nightly Price", f"${filtered['price'].median():.0f}" if len(filtered) else "$0")
m3.metric("Average Nightly Price", f"${filtered['price'].mean():.0f}" if len(filtered) else "$0")
m4.metric("Neighborhoods", f"{filtered['neighbourhood'].nunique():,}")

col_map, col_tbl = st.columns([1.4, 1])
with col_map:
    st.subheader("Listing Coordinates Map")
    st.map(filtered[["latitude", "longitude"]].dropna().head(10000))

with col_tbl:
    st.subheader("Median Price by Borough & Room Type")
    borough_sum = (
        filtered.groupby("neighbourhood_group", as_index=False)
        .agg(listings=("id", "count"), median_price=("price", "median"), mean_price=("price", "mean"))
        .sort_values("median_price", ascending=False)
    )
    room_sum = (
        filtered.groupby(["neighbourhood_group", "room_type"], as_index=False)
        .agg(listings=("id", "count"), median_price=("price", "median"))
        .sort_values(["neighbourhood_group", "median_price"], ascending=[True, False])
    )
    st.dataframe(borough_sum, use_container_width=True, hide_index=True)
    st.dataframe(room_sum, use_container_width=True, hide_index=True)

st.divider()
st.subheader("Estimate Nightly Price by Location & Room")
with st.container(border=True):
    c1, c2, c3 = st.columns(3)
    with c1:
        b_in = st.selectbox("Borough", options=sorted(df["neighbourhood_group"].unique()))
        n_opts = sorted(df[df["neighbourhood_group"] == b_in]["neighbourhood"].unique())
        n_in = st.selectbox("Neighborhood", options=n_opts)
        r_in = st.selectbox("Room Type", options=sorted(df["room_type"].unique()))
    with c2:
        sub = df[df["neighbourhood"] == n_in]
        lat_in = st.number_input("Latitude", value=round(float(sub["latitude"].median()), 5), format="%.5f")
        lon_in = st.number_input("Longitude", value=round(float(sub["longitude"].median()), 5), format="%.5f")
        min_nights = st.slider("Minimum Nights", min_value=1, max_value=30, value=2)
    with c3:
        reviews_in = st.slider("Total Reviews", min_value=0, max_value=300, value=15)
        rpm_in = st.slider("Reviews per Month", min_value=0.0, max_value=10.0, value=1.2, step=0.1)
        host_listings = st.slider("Host Listings Count", min_value=1, max_value=20, value=1)
        avail_in = st.slider("Availability (days/year)", min_value=0, max_value=365, value=180)

if st.button("Predict Nightly Price", type="primary"):
    sample = pd.DataFrame(
        [
            {
                "neighbourhood_group": b_in,
                "neighbourhood": n_in,
                "room_type": r_in,
                "latitude": lat_in,
                "longitude": lon_in,
                "minimum_nights": min_nights,
                "number_of_reviews": reviews_in,
                "reviews_per_month": rpm_in,
                "calculated_host_listings_count": host_listings,
                "availability_365": avail_in,
            }
        ],
        columns=bundle["features"],
    )
    pred_price = float(pipeline.predict(sample)[0])
    st.success(f"Estimated Nightly Price: ${pred_price:.2f} / night")

with st.expander("Top Price Drivers Learned by the Model"):
    st.dataframe(pd.DataFrame(bundle["top_drivers"]), use_container_width=True, hide_index=True)
