import openmeteo_requests
import requests_cache
import pandas as pd
from retry_requests import retry
from datetime import datetime, timedelta


def get_douala_climate():
    cache_session = requests_cache.CachedSession('.cache', expire_after=3600)
    retry_session = retry(cache_session, retries=5, backoff_factor=0.2)
    om = openmeteo_requests.Client(session=retry_session)

    # Douala coordinates
    LAT = 4.0511
    LON = 9.7679

    # Get last 8 weeks of data for lag features
    end_date   = datetime.today() - timedelta(days=7)
    start_date = end_date - timedelta(weeks=8)

    url = "https://archive-api.open-meteo.com/v1/archive"
    params = {
        "latitude":  LAT,
        "longitude": LON,
        "start_date": start_date.strftime("%Y-%m-%d"),
        "end_date":   end_date.strftime("%Y-%m-%d"),
        "daily": [
            "precipitation_sum",
            "temperature_2m_max",
            "temperature_2m_min",
            "relative_humidity_2m_max"
        ],
        "timezone": "Africa/Douala"
    }

    responses = om.weather_api(url, params=params)
    response  = responses[0]
    daily     = response.Daily()

    df = pd.DataFrame({
        "date": pd.date_range(
            start=pd.to_datetime(daily.Time(), unit="s", utc=True),
            end=pd.to_datetime(daily.TimeEnd(), unit="s", utc=True),
            freq=pd.Timedelta(seconds=daily.Interval()),
            inclusive="left"
        ),
        "rainfall_mm": daily.Variables(0).ValuesAsNumpy(),
        "temp_max":    daily.Variables(1).ValuesAsNumpy(),
        "temp_min":    daily.Variables(2).ValuesAsNumpy(),
        "humidity":    daily.Variables(3).ValuesAsNumpy(),
    })

    df["date"] = df["date"].dt.tz_localize(None)

    # Convert to weekly
    df_weekly = df.groupby(
        pd.Grouper(key="date", freq="W")
    ).agg({
        "rainfall_mm": "sum",
        "temp_max":    "mean",
        "temp_min":    "mean",
        "humidity":    "mean"
    }).reset_index()

    df_weekly = df_weekly.dropna().reset_index(drop=True)

    # Get the most recent complete week
    latest = df_weekly.iloc[-1]

    # Get lag weeks
    def get_week(weeks_ago):
        idx = len(df_weekly) - 1 - weeks_ago
        if idx >= 0:
            return df_weekly.iloc[idx]
        return df_weekly.iloc[0]

    week_2w = get_week(2)
    week_4w = get_week(4)

    # Compute rolling averages over last 4 weeks
    last_4 = df_weekly.tail(4)

    # Month and season
    month = latest["date"].month

    def get_season(m):
        if m in [4, 5, 6]:   return 3
        elif m in [9,10,11]:  return 2
        elif m in [12, 1, 2]: return 0
        else:                  return 1

    season = get_season(month)

    features = {
        "rainfall_mm":     float(latest["rainfall_mm"]),
        "temp_max":        float(latest["temp_max"]),
        "temp_min":        float(latest["temp_min"]),
        "humidity":        float(latest["humidity"]),
        "month":           int(month),
        "season":          int(season),
        "rainfall_lag_2w": float(week_2w["rainfall_mm"]),
        "rainfall_lag_4w": float(week_4w["rainfall_mm"]),
        "temp_lag_2w":     float(week_2w["temp_max"]),
        "humidity_lag_2w": float(week_2w["humidity"]),
        "rainfall_4w_avg": float(last_4["rainfall_mm"].mean()),
        "temp_4w_avg":     float(last_4["temp_max"].mean()),
        "humidity_4w_avg": float(last_4["humidity"].mean()),
    }

    return features