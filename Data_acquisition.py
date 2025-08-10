import requests
import pandas as pd

# Example: Bengaluru coordinates
lat, lon = 12.97, 77.59

url = f"https://archive-api.open-meteo.com/v1/archive?latitude={lat}&longitude={lon}&start_date=2024-01-01&end_date=2024-01-31&hourly=wind_speed_10m&timezone=auto"

response = requests.get(url)
data = response.json()

# Convert to DataFrame
df = pd.DataFrame(data['hourly'])
df['time'] = pd.to_datetime(df['time'])
df.head()

# Rename columns if needed
df = df.rename(columns={'wind_speed_10m': 'wind_speed'})

# Remove missing/nulls
df = df.dropna()

# Optional: Add date and hour separately
df['date'] = df['time'].dt.date
df['hour'] = df['time'].dt.hour

location_info = {
    'location': 'Bengaluru',
    'latitude': lat,
    'longitude': lon,
    'elevation': data.get('elevation', 'NA')
}

# Add to DataFrame (optional)
df['location'] = location_info['location']
df['lat'] = lat
df['lon'] = lon

df.to_csv("bengaluru_wind_jan2024.csv", index=False)
