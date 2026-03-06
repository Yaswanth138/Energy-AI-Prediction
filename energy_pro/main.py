# ==========================================
# 1. Import Libraries
# ==========================================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib

from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, r2_score

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping


# ==========================================
# 2. Load Dataset
# ==========================================
df = pd.read_csv("energydata_complete.csv")

df['date'] = pd.to_datetime(df['date'])
df = df.sort_values('date')


# ==========================================
# 3. Smooth Target & Create Difference
# ==========================================
df['Appliances'] = df['Appliances'].rolling(window=6).mean()
df['Appliances_diff'] = df['Appliances'].diff()

df = df.dropna()


# ==========================================
# 4. Feature Selection
# ==========================================
df = df.drop(columns=['date', 'lights'])

target_column = 'Appliances_diff'

X = df.drop(columns=[target_column])
y = df[target_column]


# ==========================================
# 5. Scale Data
# ==========================================
scaler_X = MinMaxScaler()
scaler_y = MinMaxScaler()

X_scaled = scaler_X.fit_transform(X)
y_scaled = scaler_y.fit_transform(y.values.reshape(-1,1))

# SAVE SCALERS (IMPORTANT FOR WEB APP)
joblib.dump(scaler_X, "scaler_X.pkl")
joblib.dump(scaler_y, "scaler_y.pkl")

print("Scalers saved successfully!")


# ==========================================
# 6. Create Sequences (48 steps = 8 hours)
# ==========================================
def create_sequences(X, y, time_steps=48):

    X_seq = []
    y_seq = []

    for i in range(len(X) - time_steps):

        X_seq.append(X[i:i+time_steps])
        y_seq.append(y[i+time_steps])

    return np.array(X_seq), np.array(y_seq)


time_steps = 48

X_seq, y_seq = create_sequences(X_scaled, y_scaled, time_steps)


# ==========================================
# 7. Train-Test Split
# ==========================================
split = int(0.8 * len(X_seq))

X_train, X_test = X_seq[:split], X_seq[split:]
y_train, y_test = y_seq[:split], y_seq[split:]


# ==========================================
# 8. Build LSTM Model
# ==========================================
model = Sequential()

model.add(
    LSTM(
        128,
        return_sequences=True,
        input_shape=(X_train.shape[1], X_train.shape[2])
    )
)

model.add(Dropout(0.3))

model.add(LSTM(64))
model.add(Dropout(0.3))

model.add(Dense(32, activation='relu'))
model.add(Dense(1))

model.compile(
    optimizer='adam',
    loss='mse'
)


early_stop = EarlyStopping(
    monitor='val_loss',
    patience=5,
    restore_best_weights=True
)


# ==========================================
# 9. Train Model
# ==========================================
history = model.fit(

    X_train,
    y_train,

    epochs=50,
    batch_size=64,

    validation_data=(X_test, y_test),

    callbacks=[early_stop],

    verbose=1
)


# ==========================================
# 10. Predictions
# ==========================================
y_pred = model.predict(X_test)

y_test_inv = scaler_y.inverse_transform(y_test)
y_pred_inv = scaler_y.inverse_transform(y_pred)


# ==========================================
# 11. Reconstruct Original Values
# ==========================================
original_appliances = df['Appliances'].values

start_index = split + time_steps

last_values = original_appliances[start_index-1:-1]

y_pred_reconstructed = last_values + y_pred_inv.flatten()
y_test_reconstructed = last_values + y_test_inv.flatten()


# ==========================================
# 12. Evaluation
# ==========================================
mae = mean_absolute_error(y_test_reconstructed, y_pred_reconstructed)

r2 = r2_score(y_test_reconstructed, y_pred_reconstructed)

print("\nFINAL RESULTS")
print("MAE:", round(mae, 2))
print("R²:", round(r2, 4))


# ==========================================
# 13. Baseline Comparison
# ==========================================
baseline_pred = y_test_reconstructed[:-1]
baseline_true = y_test_reconstructed[1:]

baseline_r2 = r2_score(baseline_true, baseline_pred)
baseline_mae = mean_absolute_error(baseline_true, baseline_pred)

print("\nBASELINE RESULTS")
print("Baseline MAE:", round(baseline_mae, 2))
print("Baseline R²:", round(baseline_r2, 4))


# ==========================================
# 14. Professional Line Plot
# ==========================================
plt.figure(figsize=(14,6))

start = 0
end = 300

plt.plot(
    y_test_reconstructed[start:end],
    label="Actual Energy",
    linewidth=2
)

plt.plot(
    y_pred_reconstructed[start:end],
    label="Predicted Energy (LSTM)",
    linewidth=2
)

plt.xlabel("Time (10-minute intervals)")
plt.ylabel("Energy Consumption (Wh)")
plt.title("LSTM Energy Consumption Forecasting")

plt.legend()
plt.grid(True, linestyle='--', alpha=0.6)

plt.tight_layout()

plt.savefig("LSTM_prediction_plot.png", dpi=300)

plt.show()


# ==========================================
# 15. Scatter Plot
# ==========================================
plt.figure(figsize=(7,7))

plt.scatter(
    y_test_reconstructed,
    y_pred_reconstructed,
    alpha=0.3
)

plt.xlabel("Actual Energy (Wh)")
plt.ylabel("Predicted Energy (Wh)")
plt.title("Actual vs Predicted Energy (LSTM)")

plt.grid(True, linestyle='--', alpha=0.6)

plt.tight_layout()

plt.savefig("LSTM_scatter_plot.png", dpi=300)

plt.show()


# ==========================================
# 16. Save Model
# ==========================================
model.save("lstm_energy_model.h5")

print("\nModel saved successfully!")