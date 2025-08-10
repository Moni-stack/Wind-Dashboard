import pandas as pd
import matplotlib.pyplot as plt

# --- Read CSVs ---
hourly_df = pd.read_csv("energy_output_72h.csv", parse_dates=["timestamp"])
daily_df = pd.read_csv("energy_output_daily_72h.csv", parse_dates=["timestamp"])

# --- 1. Hourly Wind Speed Forecast ---
plt.figure(figsize=(12, 6))
plt.plot(hourly_df["timestamp"], hourly_df["wind_m_s"], label="Forecast wind speed (m/s)", color="blue")
plt.fill_between(hourly_df["timestamp"], hourly_df["lower_ci_m_s"], hourly_df["upper_ci_m_s"], color="blue", alpha=0.2, label="Confidence interval")
plt.xlabel("Time")
plt.ylabel("Wind speed (m/s)")
plt.title("Hourly Wind Speed Forecast")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("hourly_wind_speed_forecast.png", dpi=300)
plt.show()

# --- 2. Daily Energy Forecast ---
plt.figure(figsize=(10, 6))
plt.bar(daily_df["timestamp"].dt.date, daily_df["energy_kwh"], yerr=[daily_df["energy_kwh"] - daily_df["energy_kwh_lower"], daily_df["energy_kwh_upper"] - daily_df["energy_kwh"]], capsize=5, color="orange", alpha=0.8)
plt.xlabel("Date")
plt.ylabel("Energy (kWh)")
plt.title("Daily Energy Forecast with Uncertainty")
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig("daily_energy_forecast.png", dpi=300)
plt.show()

# --- 3. Hourly Capacity Factor ---
plt.figure(figsize=(12, 6))
plt.plot(hourly_df["timestamp"], hourly_df["capacity_factor"] * 100, color="green")
plt.xlabel("Time")
plt.ylabel("Capacity Factor (%)")
plt.title("Hourly Capacity Factor Trend")
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("hourly_capacity_factor.png", dpi=300)
plt.show()

# --- 4️. Energy Output Over Time with Confidence Intervals ---
plt.figure(figsize=(10,5))
plt.plot(hourly_df["timestamp"], hourly_df["energy_kwh"], label="Energy Output (kWh)", color="orange")
plt.fill_between(hourly_df["timestamp"], hourly_df["energy_kwh_lower"], hourly_df["energy_kwh_upper"], color="orange", alpha=0.2, label="Confidence Interval")
plt.xlabel("Timestamp")
plt.ylabel("Energy (kWh)")
plt.title("Energy Output Over Time with Confidence Intervals")
plt.legend()
plt.grid(True)
plt.savefig("energy_output_over_time.png", dpi=300)
plt.show()

# --- 5️⃣ Capacity Factor Trend ---
plt.figure(figsize=(10,5))
plt.plot(hourly_df["timestamp"], hourly_df["capacity_factor"], color="purple", label="Capacity Factor")
plt.axhline(hourly_df["capacity_factor"].mean(), color="red", linestyle="--", label="Average Capacity Factor")
plt.xlabel("Timestamp")
plt.ylabel("Capacity Factor")
plt.title("Capacity Factor Trend Over Time")
plt.legend()
plt.grid(True)
plt.savefig("capacity_factor_trend.png", dpi=300)
plt.show()

# --- 6️⃣ Wind Speed vs Power Scatter Plot ---
plt.figure(figsize=(8,6))
plt.scatter(hourly_df["wind_m_s"], hourly_df["power_kw"], alpha=0.6, color="blue")
plt.xlabel("Wind Speed (m/s)")
plt.ylabel("Power Output (kW)")
plt.title("Wind Speed vs Power Output")
plt.grid(True)
plt.savefig("wind_speed_vs_power_scatter.png", dpi=300)
plt.show()


# Plot
plt.figure(figsize=(12, 6))
plt.plot(hourly_df["timestamp"], hourly_df["capacity_factor"], label="Capacity Factor", color="teal")
plt.xlabel("Time")
plt.ylabel("Capacity Factor")
plt.title("Hourly Capacity Factor Over Time")
plt.grid(True, linestyle="--", alpha=0.6)
plt.legend()

# Save as PNG
plt.savefig("capacity_factor_hourly.png", dpi=300, bbox_inches="tight")
plt.show()


# Resample to daily average
daily_cf = hourly_df.resample("D", on="timestamp")["capacity_factor"].mean().reset_index()

# Plot
plt.figure(figsize=(12, 6))
plt.plot(daily_cf["timestamp"], daily_cf["capacity_factor"], marker="o", color="darkorange", label="Daily Avg Capacity Factor")
plt.xlabel("Date")
plt.ylabel("Capacity Factor")
plt.title("Daily Average Capacity Factor")
plt.grid(True, linestyle="--", alpha=0.6)
plt.legend()

# Save PNG
plt.savefig("capacity_factor_daily.png", dpi=300, bbox_inches="tight")
plt.show()


# Extract month-year
hourly_df['month_year'] = hourly_df['timestamp'].dt.to_period('M')

# Calculate monthly average capacity factor
monthly_cf = hourly_df.groupby('month_year')['capacity_factor'].mean().reset_index()

# Plot
plt.figure(figsize=(10, 6))
plt.plot(monthly_cf['month_year'].astype(str), monthly_cf['capacity_factor'], marker='o', color='green')
plt.title('Monthly Average Capacity Factor', fontsize=14)
plt.xlabel('Month', fontsize=12)
plt.ylabel('Capacity Factor', fontsize=12)
plt.grid(True, linestyle='--', alpha=0.7)
plt.xticks(rotation=45)
plt.tight_layout()

# Save as PNG
plt.savefig("monthly_capacity_factor.png", dpi=300)
plt.show()

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Read hourly energy CSV
hourly_df = pd.read_csv("energy_output_72h.csv", parse_dates=["timestamp"])

# --- 1. Cumulative Energy Production ---
hourly_df["cumulative_energy_kwh"] = hourly_df["energy_kwh"].cumsum()

plt.figure(figsize=(10, 6))
plt.plot(hourly_df["timestamp"], hourly_df["cumulative_energy_kwh"], color="green", marker="o")
plt.title("Cumulative Energy Production (72h)", fontsize=14)
plt.xlabel("Time")
plt.ylabel("Cumulative Energy (kWh)")
plt.grid(True, linestyle="--", alpha=0.5)
plt.tight_layout()
plt.savefig("cumulative_energy_72h.png", dpi=300)
plt.close()

# --- 2. Wind Speed Distribution ---
plt.figure(figsize=(10, 6))
sns.histplot(hourly_df["wind_m_s"], kde=True, bins=15, color="skyblue")
plt.title("Wind Speed Distribution (72h)", fontsize=14)
plt.xlabel("Wind Speed (m/s)")
plt.ylabel("Frequency")
plt.grid(True, linestyle="--", alpha=0.5)
plt.tight_layout()
plt.savefig("wind_speed_distribution_72h.png", dpi=300)
plt.close()

print("✅ Saved 'cumulative_energy_72h.png' and 'wind_speed_distribution_72h.png'")

