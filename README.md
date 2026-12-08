# NYC Airbnb Prices

## About Dataset

The **New York City Airbnb Open Data** dataset (`AB_NYC_2019.csv`) contains listing details, geographic coordinates, host counts, availability, and nightly pricing for **48,895 Airbnb listings** across New York City in 2019. It is one of the most popular datasets for learning geospatial data analysis, exploratory data analysis (EDA), and location-driven price modeling.

The dataset captures what makes short-term rentals expensive in New York City, showing how borough (`neighbourhood_group`), neighborhood, latitude/longitude, and room type (`Entire home/apt`, `Private room`, `Shared room`) drive nightly rates.

## Dataset Features

- **id / name:** Listing identifier and title.
- **host_id / host_name:** Host identifier and name.
- **neighbourhood_group:** Borough (`Manhattan`, `Brooklyn`, `Queens`, `Bronx`, `Staten Island`).
- **neighbourhood:** Specific NYC neighborhood.
- **latitude / longitude:** Geographic coordinates of the listing.
- **room_type:** `Entire home/apt`, `Private room`, or `Shared room`.
- **price:** Nightly price in USD.
- **minimum_nights / availability_365:** Stay rules and annual availability.
- **number_of_reviews / reviews_per_month / last_review:** Review activity metrics.
- **calculated_host_listings_count:** Number of listings managed by the host.

## Potential Applications

- Geospatial Data Visualization & Coordinate Mapping
- Borough and Room-Type Price Benchmarking
- Supervised Price Regression (`RandomForestRegressor`)
- Feature Engineering with Location & Categorical Encoding
- Interactive Pricing Dashboards with Streamlit

## Learning Objectives

- Inspect and clean missing review columns and invalid `$0` prices.
- Map 48,000+ listings using latitude and longitude coordinates.
- Compare nightly price distributions across boroughs and room types.
- Build a `ColumnTransformer` + `Pipeline` (`StandardScaler` + `OneHotEncoder`) to model nightly rates.
- Deploy an interactive coordinate map and price estimator in Streamlit.

## Dataset Characteristics

- Number of Records: **48,895**
- Number of Features: **16**
- File Format: **CSV**
- Data Type: Structured Geospatial & Tabular Data
- Domain: Hospitality and Real Estate Analytics

This dataset is ideal for learners practicing geospatial visualization and tabular regression as well as practitioners demonstrating how strongly location drives pricing.

## Live App

[NYC Airbnb Prices (Streamlit)](https://nycairbnbprices-ythat8baubwgohpv7ze7xp.streamlit.app)
