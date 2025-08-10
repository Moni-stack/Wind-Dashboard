import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

st.set_page_config(layout="wide")
st.title("Wind Energy Feasibility Interactive Dashboard")

# Load data
hourly_df = pd.read_csv("energy_output_72h.csv", parse_dates=["timestamp"])
daily_df = pd.read_csv("energy_output_daily_72h.csv", parse_dates=["timestamp"])

total_energy = daily_df["energy_kwh"].sum()
avg_cf = hourly_df["capacity_factor"].mean() * 100
max_wind = hourly_df["wind_m_s"].max()

kpi1, kpi2, kpi3 = st.columns(3)
kpi1.metric("Total Energy (72h)", f"{total_energy:,.0f} kWh")
kpi2.metric("Average Capacity Factor", f"{avg_cf:.1f}%")
kpi3.metric("Max Wind Speed", f"{max_wind:.1f} m/s")

# 1. Hourly Wind Speed Forecast
fig1 = go.Figure()
fig1.add_trace(go.Scatter(x=hourly_df["timestamp"], y=hourly_df["wind_m_s"], mode='lines', name='Wind Speed (m/s)', line=dict(color='blue')))
fig1.add_trace(go.Scatter(
    x=pd.concat([hourly_df["timestamp"], hourly_df["timestamp"].iloc[::-1]]),
    y=pd.concat([hourly_df["upper_ci_m_s"], hourly_df["lower_ci_m_s"].iloc[::-1]]),
    fill='toself',
    fillcolor='rgba(0,0,255,0.2)',
    line=dict(color='rgba(255,255,255,0)'),
    hoverinfo="skip",
    showlegend=True,
    name='Confidence Interval',
))
fig1.update_layout(title="Hourly Wind Speed Forecast",
                   xaxis_title="Time", yaxis_title="Wind speed (m/s)")


# 2. Daily Energy Forecast with Uncertainty
fig2 = go.Figure()
fig2.add_trace(go.Bar(
    x=daily_df["timestamp"],
    y=daily_df["energy_kwh"],
    name="Energy (kWh)",
    marker_color="orange",
    error_y=dict(type='data',
                 symmetric=False,
                 array=daily_df["energy_kwh_upper"] - daily_df["energy_kwh"],
                 arrayminus=daily_df["energy_kwh"] - daily_df["energy_kwh_lower"],
                 thickness=1.5,
                 width=5),
))
fig2.update_layout(title="Daily Energy Forecast with Uncertainty",
                   xaxis_title="Date", yaxis_title="Energy (kWh)")

# 3. Hourly Capacity Factor Trend (%)
fig3 = px.line(hourly_df, x="timestamp", y=hourly_df["capacity_factor"]*100,
               labels={"x": "Time", "y": "Capacity Factor (%)"},
               title="Hourly Capacity Factor Trend")

# 4. Energy Output Over Time with Confidence Intervals
fig4 = go.Figure()
fig4.add_trace(go.Scatter(x=hourly_df["timestamp"], y=hourly_df["energy_kwh"],
                          mode='lines', name="Energy Output (kWh)", line=dict(color='orange')))
fig4.add_trace(go.Scatter(
    x=pd.concat([hourly_df["timestamp"], hourly_df["timestamp"].iloc[::-1]]),
    y=pd.concat([hourly_df["energy_kwh_upper"], hourly_df["energy_kwh_lower"].iloc[::-1]]),
    fill='toself',
    fillcolor='rgba(255,165,0,0.2)',
    line=dict(color='rgba(255,255,255,0)'),
    hoverinfo="skip",
    showlegend=True,
    name='Confidence Interval',
))

fig4.update_layout(title="Energy Output Over Time with Confidence Intervals",
                   xaxis_title="Timestamp", yaxis_title="Energy (kWh)")

# 5. Capacity Factor Trend Over Time
fig5 = go.Figure()
fig5.add_trace(go.Scatter(x=hourly_df["timestamp"], y=hourly_df["capacity_factor"],
                          mode='lines', name="Capacity Factor", line=dict(color='purple')))
fig5.add_trace(go.Scatter(x=[hourly_df["timestamp"].min(), hourly_df["timestamp"].max()],
                          y=[hourly_df["capacity_factor"].mean()] * 2,
                          mode='lines',
                          name="Average Capacity Factor",
                          line=dict(color='red', dash='dash')))
fig5.update_layout(title="Capacity Factor Trend Over Time",
                   xaxis_title="Timestamp", yaxis_title="Capacity Factor")

# 6. Wind Speed vs Power Scatter Plot
fig6 = px.scatter(hourly_df, x="wind_m_s", y="power_kw", opacity=0.6,
                  labels={"wind_m_s": "Wind Speed (m/s)", "power_kw": "Power Output (kW)"},
                  title="Wind Speed vs Power Output")

# 7. Hourly Capacity Factor Over Time
fig7 = px.line(hourly_df, x="timestamp", y="capacity_factor",
               labels={"timestamp": "Time", "capacity_factor": "Capacity Factor"},
               title="Hourly Capacity Factor Over Time")

# 8. Daily Average Capacity Factor
daily_cf = hourly_df.resample("D", on="timestamp")["capacity_factor"].mean().reset_index()
fig8 = px.line(daily_cf, x="timestamp", y="capacity_factor",
               labels={"timestamp": "Date", "capacity_factor": "Capacity Factor"},
               title="Daily Average Capacity Factor")

# 9. Monthly Average Capacity Factor
hourly_df['month_year'] = hourly_df['timestamp'].dt.to_period('M')
monthly_cf = hourly_df.groupby('month_year')['capacity_factor'].mean().reset_index()
monthly_cf['month_year'] = monthly_cf['month_year'].astype(str)
fig9 = px.line(monthly_cf, x="month_year", y="capacity_factor",
               labels={"month_year": "Month", "capacity_factor": "Capacity Factor"},
               title="Monthly Average Capacity Factor")
fig9.update_xaxes(tickangle=45)

# 10. Cumulative Energy Production (72h)
hourly_df["cumulative_energy_kwh"] = hourly_df["energy_kwh"].cumsum()
fig10 = px.line(hourly_df, x="timestamp", y="cumulative_energy_kwh",
                labels={"timestamp": "Time", "cumulative_energy_kwh": "Cumulative Energy (kWh)"},
                title="Cumulative Energy Production (72h)")

# First row
col1, col2, col3, col4, col5= st.columns(5)
with col1:
    st.plotly_chart(fig1, use_container_width=True, key="fig1")
with col2:
    st.plotly_chart(fig2, use_container_width=True, key="fig2")
with col3:
    st.plotly_chart(fig3, use_container_width=True, key="fig3")
with col4:
    st.plotly_chart(fig4, use_container_width=True, key="fig4")
with col5:
    st.plotly_chart(fig5, use_container_width=True, key="fig5")

# Third row
col6, col7, col8, col9, col10 = st.columns(5)
with col6:
    st.plotly_chart(fig6, use_container_width=True, key="fig6")
with col7:
    st.plotly_chart(fig7, use_container_width=True, key="fig7")
with col8:
    st.plotly_chart(fig8, use_container_width=True, key="fig8")
with col9:
    st.plotly_chart(fig9, use_container_width=True, key="fig9")
with col10:
    st.plotly_chart(fig10, use_container_width=True, key="fig10")


