import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, r2_score
from tensorflow.keras.models import load_model

# ---------------------------------------
# Page Settings
# ---------------------------------------
st.set_page_config(page_title="AI Energy Prediction", layout="wide")

st.title("⚡ AI Energy Consumption Prediction")

uploaded_file = st.file_uploader("Upload Dataset", type=["csv"])

# ---------------------------------------
# When dataset uploaded
# ---------------------------------------
if uploaded_file:

    data = pd.read_csv(uploaded_file)

    st.subheader("Dataset Preview")
    st.dataframe(data.head())

    # ---------------------------------------
    # DATA CLEANING (same as training)
    # ---------------------------------------

    data["date"] = pd.to_datetime(data["date"])
    data = data.sort_values("date")

    # smoothing
    data["Appliances"] = data["Appliances"].rolling(window=6).mean()

    # create diff target
    data["Appliances_diff"] = data["Appliances"].diff()

    data = data.dropna()

    # ---------------------------------------
    # Feature Selection (same as training)
    # ---------------------------------------

    data = data.drop(columns=["date", "lights"])

    target_column = "Appliances_diff"

    X = data.drop(columns=[target_column])
    y = data[target_column]

    # ---------------------------------------
    # Scaling
    # ---------------------------------------

    scaler_X = MinMaxScaler()
    scaler_y = MinMaxScaler()

    X_scaled = scaler_X.fit_transform(X)
    y_scaled = scaler_y.fit_transform(y.values.reshape(-1,1))

    # ---------------------------------------
    # Create sequences (48 steps)
    # ---------------------------------------

    seq_length = 48

    X_seq = []
    y_seq = []

    for i in range(seq_length, len(X_scaled)):
        X_seq.append(X_scaled[i-seq_length:i])
        y_seq.append(y_scaled[i])

    X_seq = np.array(X_seq)
    y_seq = np.array(y_seq)

    # ---------------------------------------
    # Train Test Split
    # ---------------------------------------

    split = int(0.8 * len(X_seq))

    X_train = X_seq[:split]
    X_test = X_seq[split:]

    y_train = y_seq[:split]
    y_test = y_seq[split:]

    # ---------------------------------------
    # Load trained model
    # ---------------------------------------

    model = load_model("lstm_energy_model.h5", compile=False)

    # ---------------------------------------
    # Prediction
    # ---------------------------------------

    predictions = model.predict(X_test)

    y_pred_inv = scaler_y.inverse_transform(predictions)
    y_test_inv = scaler_y.inverse_transform(y_test)

    # ---------------------------------------
    # Reconstruct original Appliances values
    # ---------------------------------------

    original_appliances = data["Appliances"].values

    start_index = split + seq_length

    last_values = original_appliances[start_index-1:-1]

    y_pred_reconstructed = last_values + y_pred_inv.flatten()
    y_test_reconstructed = last_values + y_test_inv.flatten()

    # ---------------------------------------
    # Metrics
    # ---------------------------------------

    mae = mean_absolute_error(y_test_reconstructed, y_pred_reconstructed)
    r2 = r2_score(y_test_reconstructed, y_pred_reconstructed)

    current_prediction = y_pred_reconstructed[-1]

    # ---------------------------------------
    # Metric Boxes
    # ---------------------------------------

    col1, col2, col3 = st.columns(3)

    col1.metric("Current Energy Prediction (Wh)", f"{current_prediction:.2f}")
    col2.metric("Mean Absolute Error", f"{mae:.2f}")
    col3.metric("R² Score", f"{r2:.4f}")

    # ---------------------------------------
    # Graph
    # ---------------------------------------

    st.subheader("Energy Prediction Graph")

    fig, ax = plt.subplots(figsize=(12,5))

    ax.plot(
        y_test_reconstructed[:200],
        label="Actual Energy",
        linewidth=2
    )

    ax.plot(
        y_pred_reconstructed[:200],
        label="Predicted Energy",
        linewidth=2
    )

    ax.set_xlabel("Time Steps")
    ax.set_ylabel("Energy Consumption (Wh)")
    ax.legend()

    ax.grid(True, linestyle="--", alpha=0.5)

    st.pyplot(fig)

else:

    st.info("Upload dataset to begin prediction.")