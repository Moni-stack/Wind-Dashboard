import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.stattools import adfuller
import pmdarima as pm
from datetime import timedelta
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.arima.model import ARIMA
from sklearn.metrics import mean_squared_error
import numpy as np


# Load the data
df = pd.read_csv("bengaluru_wind_jan2024.csv")

# Convert 'time' column to datetime
df['time'] = pd.to_datetime(df['time'])

# Set 'time' as the index
df.set_index('time', inplace=True)

# Keep only numeric columns for resampling
numeric_df = df[['wind_speed']]

# Resample to hourly average (should be hourly already, but this confirms)
numeric_df = numeric_df.resample('h').mean()

# Drop any missing values just in case
numeric_df.dropna(inplace=True)

# Plot original series
plt.figure(figsize=(14, 6))
plt.plot(numeric_df.index, numeric_df['wind_speed'], label='Hourly Wind Speed', color='green', linewidth=1)
plt.title('Hourly Wind Speed - Bengaluru Jan 2024')
plt.xlabel('Date')
plt.ylabel('Wind Speed (km/h)')
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show(block=False)

# Plot with rolling average
plt.figure(figsize=(14,6))
plt.plot(numeric_df['wind_speed'], label='Original', alpha=0.5)
plt.plot(numeric_df['wind_speed'].rolling(window=24).mean(), label='24-hour Rolling Mean', color='red')
plt.title('Wind Speed with 24-hour Rolling Average')
plt.xlabel('Date')
plt.ylabel('Wind Speed (km/h)')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show(block=False)

# Augmented Dickey-Fuller (ADF) test for stationarity
adf_result = adfuller(numeric_df['wind_speed'])
print("ADF Statistic: {:.4f}".format(adf_result[0]))
print("p-value: {:.4f}".format(adf_result[1]))

# First-order differencing to make the series stationary
diff_series = numeric_df['wind_speed'].diff().dropna()

# Re-run the ADF test on differenced series
from statsmodels.tsa.stattools import adfuller
result_diff = adfuller(diff_series)

print("After Differencing:")
print("Differenced ADF Statistic:", result_diff[0])
print("Differenced p-value:", result_diff[1])

# Optional: Plot the differenced series
plt.figure(figsize=(10, 4))
plt.plot(diff_series)
plt.title("Differenced Wind Speed Time Series")
plt.xlabel("Time")
plt.ylabel("Differenced Wind Speed")
plt.grid(True)
plt.tight_layout()
plt.show(block=False)


# Fit ARIMA using auto_arima
model = pm.auto_arima(df['wind_speed'], seasonal=True, m=24, start_p=1, start_q=1, max_p=3, max_q=3, start_P=0, start_Q=0, max_P=2, max_Q=2, d=1, D=1, trace=True, stepwise=True, suppress_warnings=True, error_action='ignore')

# Print the best ARIMA model summary
print(model.summary())

# Forecast next 8 hours
n_forecast = 8
forecast = model.predict(n_periods=n_forecast)

# Create future timestamps for plotting
last_timestamp = numeric_df.index[-1]
future_dates = [last_timestamp + timedelta(hours=i+1) for i in range(n_forecast)]

# Plot actual + forecasted wind speed
plt.figure(figsize=(10, 4))
plt.plot(numeric_df.index, numeric_df['wind_speed'], label='Observed')
plt.plot(future_dates, forecast, marker='o', color='red', label='Forecast (Next 8 hrs)')
plt.title("Wind Speed Forecast (ARIMA)")
plt.xlabel("Timestamp")
plt.ylabel("Wind Speed (km/h)")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show(block=False)

# Split the data into train and test sets (80% train, 20% test)
train_size = int(len(df) * 0.8)
train, test = df['wind_speed'].iloc[:train_size], df['wind_speed'].iloc[train_size:]

# Fit the ARIMA model (p=1, d=1, q=1 for now; you can tune it later)
model = ARIMA(train, order=(1, 1, 1))
model_fit = model.fit()

# Forecast for the test period
forecast = model_fit.forecast(steps=len(test))

# Evaluate the forecast
rmse = np.sqrt(mean_squared_error(test, forecast))
print(f"Root Mean Squared Error (RMSE): {rmse:.3f}")

# Plot actual vs predicted
plt.figure(figsize=(12, 5))
plt.plot(test.index, test, label='Actual', color='blue')
plt.plot(test.index, forecast, label='Forecast', color='orange')
plt.title('Wind Speed Forecast vs Actual')
plt.xlabel('Timestamp')
plt.ylabel('Wind Speed (m/s)')
plt.legend()
plt.tight_layout()
plt.show()

# Step: Refit ARIMA model on full dataset for residual analysis
final_model = ARIMA(df['wind_speed'], order=(1, 1, 1))  # Or use your tuned order
final_model_fit = final_model.fit()

# Forecast in-sample (one-step ahead predictions)
in_sample_preds = final_model_fit.predict(start=1, end=len(df['wind_speed']) - 1, dynamic=False)

# Align actual values to match predicted index (due to differencing)
actual = df['wind_speed'].iloc[1:]

# Compute residuals
residuals = actual - in_sample_preds
residuals.name = "Residuals"

# Plot residuals
plt.figure(figsize=(12, 5))
plt.subplot(121)
residuals.plot(title="Residuals")
plt.subplot(122)
residuals.plot(kind='kde', title='Density')
plt.tight_layout()
plt.show()

# Print summary stats
print("Residual Mean:", residuals.mean())
print("Residual Std Dev:", residuals.std())

# Ljung-Box test
ljung_box_result = acorr_ljungbox(residuals, lags=[10], return_df=True)
print(ljung_box_result)

# ACF and PACF plots
plt.figure(figsize=(12, 6))
plt.subplot(1, 2, 1)
plot_acf(residuals, lags=50, ax=plt.gca())
plt.title("ACF of Residuals")

plt.subplot(1, 2, 2)
plot_pacf(residuals, lags=50, ax=plt.gca())
plt.title("PACF of Residuals")

plt.tight_layout()
plt.show()

from statsmodels.tsa.statespace.sarimax import SARIMAX

manual_model = SARIMAX(df['wind_speed'], order=(3,1,3), seasonal_order=(2,1,2,24), enforce_stationarity=False, enforce_invertibility=False)

results = manual_model.fit()
print(results.summary())

from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf

"""
# ======================
# 1. Load & Prepare Data
# ======================
df = pd.read_csv("bengaluru_wind_jan2024.csv", parse_dates=["time"])
df.set_index("time", inplace=True)
df = df.asfreq("H")  # Ensure hourly frequency

# Fill missing values
df['wind_speed'] = df['wind_speed'].interpolate()

# ======================
# 2. Train/Test Split
# ======================
train = df.iloc[:-72]  # Train on all except last 72 hours
test = df.iloc[-72:]   # Last 72 hours as test

# ======================
# 3. Auto ARIMA to find params
# ======================
auto_model = pm.auto_arima(
    train['wind_speed'],
    seasonal=True,
    m=24,  # daily seasonality in hourly data
    stepwise=True,
    suppress_warnings=True
)
print("Auto ARIMA Order:", auto_model.order)
print("Seasonal Order:", auto_model.seasonal_order)

# ======================
# 4. Fit SARIMAX with best params
# ======================
order = auto_model.order
seasonal_order = auto_model.seasonal_order

sarimax_model = SARIMAX(
    train['wind_speed'],
    order=order,
    seasonal_order=seasonal_order,
    enforce_stationarity=False,
    enforce_invertibility=False
)
sarimax_fit = sarimax_model.fit(disp=False)
print(sarimax_fit.summary())

# ======================
# 5. 72-hour Forecast
# ======================
forecast_steps = 72
forecast_res = sarimax_fit.get_forecast(steps=forecast_steps)
forecast_mean = forecast_res.predicted_mean
conf_int = forecast_res.conf_int()

# ======================
# 6. Plot Forecast
# ======================
plt.figure(figsize=(14, 6))
plt.plot(train.index, train['wind_speed'], label="Training Data", color="blue")
plt.plot(test.index, test['wind_speed'], label="Actual Test Data", color="green")
plt.plot(forecast_mean.index, forecast_mean, label="SARIMAX 72-Hour Forecast", color="red")

# Confidence Interval Shading
plt.fill_between(
    forecast_mean.index,
    conf_int.iloc[:, 0],
    conf_int.iloc[:, 1],
    color="pink",
    alpha=0.3,
    label="Confidence Interval"
)

plt.title("72-Hour Wind Speed Forecast with SARIMAX")
plt.xlabel("Time")
plt.ylabel("Wind Speed (m/s)")
plt.legend()
plt.show()

# ======================
# 7. Error Metrics
# ======================
from sklearn.metrics import mean_squared_error, mean_absolute_error

rmse = np.sqrt(mean_squared_error(test['wind_speed'], forecast_mean))
mae = mean_absolute_error(test['wind_speed'], forecast_mean)
print(f"RMSE: {rmse:.2f}")
print(f"MAE: {mae:.2f}")
"""

from statsmodels.tsa.statespace.sarimax import SARIMAX

# Load your data
df = pd.read_csv("bengaluru_wind_jan2024.csv", parse_dates=["time"])
df = df.sort_values("time")
df.set_index("time", inplace=True)

# Fit the seasonal SARIMAX model from Auto ARIMA results
model = SARIMAX(
    df["wind_speed"],
    order=(1, 1, 2),
    seasonal_order=(2, 0, 0, 24),
    enforce_stationarity=False,
    enforce_invertibility=False
)

results = model.fit(disp=False)

# Forecast 72 hours ahead
forecast = results.get_forecast(steps=72)
pred_mean = forecast.predicted_mean
conf_int = forecast.conf_int()

# Build forecast DataFrame
forecast_index = pd.date_range(
    start=df.index[-1] + pd.Timedelta(hours=1),
    periods=72,
    freq="H"
)

forecast_df = pd.DataFrame({
    "forecast": pred_mean.values,
    "lower_ci": conf_int.iloc[:, 0].values,
    "upper_ci": conf_int.iloc[:, 1].values
}, index=forecast_index)

# Plot
plt.figure(figsize=(12, 6))
plt.plot(df.index, df["wind_speed"], label="Observed", color="blue")
plt.plot(forecast_df.index, forecast_df["forecast"], label="72h Forecast", color="orange")
plt.fill_between(forecast_df.index, forecast_df["lower_ci"], forecast_df["upper_ci"], color="orange", alpha=0.2)
plt.title("72-Hour Wind Speed Forecast (SARIMAX)")
plt.xlabel("Time")
plt.ylabel("Wind Speed (m/s)")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

forecast_df.to_csv("72_hours.csv", index=False)
