import numpy as np
import pandas as pd
import streamlit as st

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression


# -------------------------------
# 1. Load data and train the model
# -------------------------------
@st.cache_data
def load_and_train():
    # 🔹 CSV file from your system
    data_path = r"C:\Users\KIIT0001\Downloads\archive\auto-mpg.csv"

    # 1. Read CSV normally (it's comma-separated and already has a header)
    df = pd.read_csv(data_path)

    # 2. Standardize column names (Kaggle usually uses 'model year', 'car name')
    df = df.rename(columns={
        'model year': 'model_year',
        'car name': 'car_name'
    })

    # 3. Make sure expected columns exist
    expected_cols = [
        "mpg", "cylinders", "displacement", "horsepower",
        "weight", "acceleration", "model_year", "origin", "car_name"
    ]
    missing = [c for c in expected_cols if c not in df.columns]
    if missing:
        st.error(f"Missing columns in CSV: {missing}")
        st.stop()

    # 4. Convert numeric columns
    numeric_cols = [
        "mpg", "cylinders", "displacement", "horsepower",
        "weight", "acceleration", "model_year", "origin"
    ]
    df[numeric_cols] = df[numeric_cols].apply(
        pd.to_numeric,
        errors="coerce"   # invalid values -> NaN
    )

    # 5. Handle missing horsepower
    horsepower_median = df["horsepower"].median(skipna=True)
    df["horsepower"] = df["horsepower"].fillna(horsepower_median)

    # 6. Drop rows where target or critical features are missing
    df = df.dropna(subset=["mpg", "horsepower", "weight", "displacement"])

    # 7. Map origin to names and one-hot encode
    origin_mapping = {1: "USA", 2: "Europe", 3: "Japan"}
    df["origin_name"] = df["origin"].map(origin_mapping)

    df = pd.get_dummies(df, columns=["origin_name"], drop_first=True)

    # 8. Drop car_name (not using text in this model)
    df = df.drop(columns=["car_name"], errors="ignore")

    # 9. Define features and target
    y = df["mpg"]
    X = df.drop(columns=["mpg", "origin"], errors="ignore")

    # 🔎 Optional sanity checks while debugging:
    # st.write("DF shape after cleaning:", df.shape)
    # st.write("X shape:", X.shape, "y length:", len(y))
    # st.write("Columns:", X.columns.tolist())

    if len(df) == 0:
        st.error("After cleaning, no rows are left in the dataset. Check the CSV format.")
        st.stop()

    # 10. Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # 11. Scaling
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)

    # 12. Train Linear Regression model
    model = LinearRegression()
    model.fit(X_train_scaled, y_train)

    feature_columns = X.columns

    return model, scaler, feature_columns



def predict_mpg(model, scaler, feature_columns,
                cylinders, displacement, horsepower, weight,
                acceleration, model_year, origin_code):
    """
    Build a single-row dataframe from user inputs,
    align it with training feature columns, scale, and predict MPG.
    origin_code: 1 = USA, 2 = Europe, 3 = Japan
    """
    origin_mapping = {1: "USA", 2: "Europe", 3: "Japan"}
    origin_name = origin_mapping[origin_code]

    # Base data dict
    data = {
        "cylinders": [cylinders],
        "displacement": [displacement],
        "horsepower": [horsepower],
        "weight": [weight],
        "acceleration": [acceleration],
        "model_year": [model_year],
        "origin": [origin_code],  # will be dropped later like in training
        "origin_name": [origin_name],
    }

    temp_df = pd.DataFrame(data)

    # One-hot encode origin_name in the same way
    temp_df = pd.get_dummies(temp_df, columns=["origin_name"], drop_first=True)

    # Drop 'origin' (we used dummies instead)
    temp_df.drop(columns=["origin"], inplace=True)

    # Make sure all training feature columns exist
    for col in feature_columns:
        if col not in temp_df.columns:
            temp_df[col] = 0

    # Reorder columns to match training
    temp_df = temp_df[feature_columns]

    # Scale
    temp_scaled = scaler.transform(temp_df)

    # Predict
    mpg_pred = model.predict(temp_scaled)[0]
    return mpg_pred


# -------------------------------
# 2. Streamlit App UI
# -------------------------------
def main():
    st.title("🚗 Car MPG Prediction App")
    st.write("Predict a car's Mileage (MPG) using a Linear Regression model trained on the Auto MPG dataset.")

    # Load model, scaler, and feature columns
    with st.spinner("Training model in the background... (only first run)"):
        model, scaler, feature_columns = load_and_train()

    st.subheader("Input Car Specifications")

    cylinders = st.slider("Cylinders", min_value=3, max_value=8, value=4, step=1)
    displacement = st.number_input("Engine Displacement (cu-in)", min_value=60.0, max_value=500.0, value=140.0, step=1.0)
    horsepower = st.number_input("Horsepower", min_value=40.0, max_value=250.0, value=90.0, step=1.0)
    weight = st.number_input("Weight (lbs)", min_value=1500.0, max_value=5500.0, value=2400.0, step=10.0)
    acceleration = st.number_input("Acceleration (0-60 mph time)", min_value=8.0, max_value=30.0, value=15.0, step=0.1)
    model_year = st.slider("Model Year (last two digits)", min_value=70, max_value=82, value=76, step=1)

    origin_label = st.selectbox("Origin", ["USA (1)", "Europe (2)", "Japan (3)"])
    if "USA" in origin_label:
        origin_code = 1
    elif "Europe" in origin_label:
        origin_code = 2
    else:
        origin_code = 3

    if st.button("Predict MPG"):
        mpg_pred = predict_mpg(
            model, scaler, feature_columns,
            cylinders, displacement, horsepower, weight,
            acceleration, model_year, origin_code
        )

        st.success(f"Estimated MPG: **{mpg_pred:.2f}**")
        st.write("Note: This prediction is based on a Linear Regression model trained on the classic Auto MPG dataset.")


if __name__ == "__main__":
    main()
