import streamlit as st
import numpy as np
import pandas as pd
import joblib
import tensorflow as tf

st.set_page_config(page_title="Retail Demand Forecaster", page_icon="📈", layout="wide")
st.title("Retail Store & SKU Demand Forecaster (Conv1D + GRU)")
st.markdown(
    "Global deep learning time-series model trained across **10 stores × 50 items (500 SKUs)** "
    "| **Validation MAPE:** `13.33%` | **MAE:** `5.84 units`"
)

@st.cache_resource
def load_assets():
    model = tf.keras.models.load_model("retail_forecaster.keras")
    artifacts = joblib.load("forecast_artifacts.pkl")
    return model, artifacts

def add_features(df):
    df = df.copy()
    df["dow_sin"] = np.sin(2 * np.pi * df["date"].dt.dayofweek / 7.0)
    df["dow_cos"] = np.cos(2 * np.pi * df["date"].dt.dayofweek / 7.0)
    df["month_sin"] = np.sin(2 * np.pi * df["date"].dt.month / 12.0)
    df["month_cos"] = np.cos(2 * np.pi * df["date"].dt.month / 12.0)
    return df

model, artifacts = load_assets()
scaler = artifacts["scaler"]
sales_scaler = artifacts["sales_scaler"]
feature_cols = ["sales", "store", "item", "dow_sin", "dow_cos", "month_sin", "month_cos"]

# Highlighted Model Scope & Scaling Notice right at the top of the app
with st.expander("⚠️ Important Model Scope & Scaling Guidelines (Read Before Uploading Custom Data)", expanded=True):
    st.warning(
        "**Scale Limitation:** Because `sales_scaler` was fitted on the training dataset (**0 to 231 units/day**), "
        "this pre-trained model works best on new retail datasets whose daily sales fall within a similar range (**0–250 units/day**). "
        "If your dataset has completely different scales (e.g., **10,000 units/day** or hourly energy data), "
        "**retrain the model on that dataset** rather than using pre-trained weights fitted on 0–231 unit retail sales."
    )

st.sidebar.header("1. Data Source")
uploaded_file = st.sidebar.file_uploader(
    "Upload new CSV (optional)",
    type=["csv"],
    help="Must contain 'date' and 'sales' (plus optional 'store' and 'item'), with at least 60 days of history and daily sales ~0–250 units."
)

forecast_days = st.sidebar.slider("Forecast Horizon (Days)", min_value=7, max_value=90, value=30)

# CASE A: User uploads a new CSV dataset
if uploaded_file is not None:
    try:
        raw_df = pd.read_csv(uploaded_file)
        if not {"date", "sales"}.issubset(raw_df.columns):
            st.error("CSV must contain at least 'date' and 'sales' columns.")
            st.stop()

        if "store" not in raw_df.columns:
            raw_df["store"] = 1
        if "item" not in raw_df.columns:
            raw_df["item"] = 1

        raw_df["date"] = pd.to_datetime(raw_df["date"])
        raw_df = raw_df.sort_values(["store", "item", "date"]).reset_index(drop=True)

        stores = sorted(raw_df["store"].unique())
        items = sorted(raw_df["item"].unique())
        selected_store = st.sidebar.selectbox("Select Store", stores)
        selected_item = st.sidebar.selectbox("Select Item", items)

        sub_df = raw_df[(raw_df["store"] == selected_store) & (raw_df["item"] == selected_item)].copy()

        if len(sub_df) < 60:
            st.warning(f"Need at least 60 days of history for this series (found {len(sub_df)} rows).")
            st.stop()

        # Automatic out-of-range check on uploaded sales values
        max_uploaded_sales = sub_df["sales"].max()
        if max_uploaded_sales > 250:
            st.error(
                f"🚨 **Out-of-Scale Data Detected:** Your uploaded series reaches **{max_uploaded_sales:,.0f} units/day**, "
                "which exceeds the **0–231 units/day** range this model was trained on. "
                "Predictions will be clipped or inaccurate—please retrain the model on this dataset."
            )

        # Take the last 60 days, engineer features, and scale
        recent_60 = add_features(sub_df.tail(60))
        scaled_window = scaler.transform(recent_60[feature_cols])
        input_window = np.expand_dims(scaled_window, axis=0)  # Shape: (1, 60, 7)

        last_date = sub_df["date"].max()
        forecast_dates = pd.date_range(start=last_date + pd.Timedelta(days=1), periods=forecast_days, freq="D")

    except Exception as e:
        st.error(f"Error processing uploaded CSV: {e}")
        st.stop()

# CASE B: Default built-in dataset
else:
    st.sidebar.info("Using built-in 2017 retail dataset (0–231 units/day). Upload a CSV above to forecast custom data.")
    selected_store = st.sidebar.selectbox("Select Store (1–10)", list(range(1, 11)))
    selected_item = st.sidebar.selectbox("Select Item SKU (1–50)", list(range(1, 51)))

    scaled_store = (selected_store - 1) / 9.0
    scaled_item = (selected_item - 1) / 49.0
    match_idx = next(
        idx for idx, (s, i) in enumerate(artifacts["series_keys"])
        if np.isclose(s, scaled_store) and np.isclose(i, scaled_item)
    )
    input_window = artifacts["X_test_final"][match_idx:match_idx + 1]
    forecast_dates = pd.date_range(start="2018-01-01", periods=forecast_days, freq="D")

# Run prediction
pred_scaled = model.predict(input_window, verbose=0)
pred_sales = np.clip(sales_scaler.inverse_transform(pred_scaled).flatten()[:forecast_days], 0, None)

result_df = pd.DataFrame({
    "Date": forecast_dates,
    "Day": forecast_dates.day_name(),
    "Store": selected_store,
    "Item": selected_item,
    "Predicted Sales (Units)": np.round(pred_sales, 2)
})

c1, c2, c3 = st.columns(3)
c1.metric(f"Total {forecast_days}-Day Demand", f"{result_df['Predicted Sales (Units)'].sum():,.0f} units")
c2.metric("Daily Average", f"{result_df['Predicted Sales (Units)'].mean():.1f} units/day")
c3.metric("Peak Day Forecast", f"{result_df['Predicted Sales (Units)'].max():.1f} units")

st.line_chart(result_df.set_index("Date")["Predicted Sales (Units)"])
st.dataframe(result_df, use_container_width=True, hide_index=True)