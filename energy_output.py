import pandas as pd
import numpy as np
from datetime import timedelta

# ---------- User settings ----------
# Path to your 72-hour forecast CSV (columns: forecast, lower_ci, upper_ci)
FORECAST_CSV = "72_hours.csv"

# If your CSV has no timestamps, script will create hourly timestamps starting now.
# To set a custom starting timestamp, replace None with pd.Timestamp("2025-08-09 14:00")
START_TIMESTAMP = None

# Turbine parameters (you can change these)
RATED_POWER_KW = 3000.0   # 3 MW turbine -> 3000 kW
CUT_IN_MS = 3.0           # typical cut-in speed (m/s)
RATED_SPEED_MS = 12.0     # speed at which turbine reaches rated power (m/s)
CUT_OUT_MS = 25.0         # turbine stops at this speed (m/s)


# ---------- Helper: power curve ----------
def power_from_windspeed(v_ms, rated_kw=RATED_POWER_KW, cut_in=CUT_IN_MS, rated_speed=RATED_SPEED_MS, cut_out=CUT_OUT_MS):
    """
    Simple engineered power-curve:
      - 0 for v < cut_in
      - cubic ramp between cut_in and rated_speed (scaled to rated_kw)
      - rated_kw for v in [rated_speed, cut_out)
      - 0 for v >= cut_out
    This is a smooth, physical-ish approximate curve (not manufacturer's exact curve).
    """
    v = np.array(v_ms, dtype=float)
    p = np.zeros_like(v)

    # Conditions
    below = v < cut_in
    ramp = (v >= cut_in) & (v < rated_speed)
    rated = (v >= rated_speed) & (v < cut_out)
    above = v >= cut_out

    # Cubic ramp (normalized between cut_in and rated_speed)
    if rated_speed > cut_in:
        # Use cubic scaling of (v^3 - cut_in^3) over (rated^3 - cut_in^3)
        numerator = np.maximum(v**3 - cut_in**3, 0.0)
        denom = (rated_speed**3 - cut_in**3)
        # avoid division by zero
        denom = denom if denom != 0 else 1.0
        p[ramp] = rated_kw * (numerator[ramp] / denom)

    # rated region
    p[rated] = rated_kw

    # below and above already zero
    return p

# ---------- Load forecast CSV ----------
df = pd.read_csv(FORECAST_CSV)

# Validate required columns
required_cols = {"forecast", "lower_ci", "upper_ci"}
if not required_cols.issubset(df.columns):
    raise ValueError(f"CSV must contain columns: {required_cols}. Found: {set(df.columns)}")

# ---------- Unit detection & conversion ----------
# Heuristic: if values look large (>30), assume km/h and convert to m/s
max_val = df["forecast"].abs().max()
if max_val > 30:
    print(f"[INFO] Forecast max = {max_val:.1f} -> assuming values are km/h. Converting to m/s.")
    df["wind_m_s"] = df["forecast"] / 3.6
    df["lower_ci_m_s"] = df["lower_ci"] / 3.6
    df["upper_ci_m_s"] = df["upper_ci"] / 3.6
else:
    df["wind_m_s"] = df["forecast"]
    df["lower_ci_m_s"] = df["lower_ci"]
    df["upper_ci_m_s"] = df["upper_ci"]

# ---------- Create timestamps if missing ----------
if "timestamp" not in df.columns:
    if START_TIMESTAMP is None:
        start_ts = pd.Timestamp.now().floor('H')
    else:
        start_ts = pd.to_datetime(START_TIMESTAMP)
    df_length = len(df)
    timestamps = [start_ts + timedelta(hours=i) for i in range(df_length)]
    df.insert(0, "timestamp", timestamps)
else:
    # ensure parsed datetimes
    df["timestamp"] = pd.to_datetime(df["timestamp"])

df.set_index("timestamp", inplace=True)

# ---------- Map wind speed -> power (kW) ----------
df["power_kw"] = power_from_windspeed(df["wind_m_s"].values)

# hourly energy in kWh (power_kw * 1 hour)
df["energy_kwh"] = df["power_kw"] * 1.0

# also compute for lower/upper CI (for conservative/optimistic energy range)
df["power_kw_lower"] = power_from_windspeed(df["lower_ci_m_s"].values)
df["power_kw_upper"] = power_from_windspeed(df["upper_ci_m_s"].values)
df["energy_kwh_lower"] = df["power_kw_lower"] * 1.0
df["energy_kwh_upper"] = df["power_kw_upper"] * 1.0

# ---------- Daily summaries ----------
daily = df[["energy_kwh", "energy_kwh_lower", "energy_kwh_upper"]].resample("D").sum()

# capacity factor per hour and average capacity factor for span
df["capacity_factor"] = df["power_kw"] / RATED_POWER_KW
avg_capacity_factor = df["capacity_factor"].mean()
avg_capacity_factor_pct = avg_capacity_factor * 100.0

# ---------- Totals & Summary ----------
total_kwh = df["energy_kwh"].sum()
total_kwh_lower = df["energy_kwh_lower"].sum()
total_kwh_upper = df["energy_kwh_upper"].sum()

total_mwh = total_kwh / 1000.0
print("\n--- 72-hour energy summary ---")
print(f"Rated power (kW): {RATED_POWER_KW:.0f} kW")
print(f"Total energy (72h): {total_kwh:.1f} kWh  ({total_mwh:.3f} MWh)")
print(f"Range (lower -> upper) from CI: {total_kwh_lower:.1f} -> {total_kwh_upper:.1f} kWh")
print(f"Average capacity factor (72h): {avg_capacity_factor_pct:.2f}%")
print("\nDaily energy (kWh):")
print(daily)

# ---------- Export results ----------
out_df = df[[
    "wind_m_s", "lower_ci_m_s", "upper_ci_m_s",
    "power_kw", "power_kw_lower", "power_kw_upper",
    "energy_kwh", "energy_kwh_lower", "energy_kwh_upper",
    "capacity_factor"
]].copy()

out_csv = "energy_output_72h.csv"
out_df.to_csv(out_csv, index=True)  # timestamp index included
daily.to_csv("energy_output_daily_72h.csv")

print(f"\nExported hourly energy to: {out_csv}")
print(f"Exported daily totals to: energy_output_daily_72h.csv")
