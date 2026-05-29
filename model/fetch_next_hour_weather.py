from __future__ import annotations

import os
import sys
from datetime import date, datetime, timedelta

import pandas as pd
import requests

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from db.repository import get_districts
from db.repository import get_connection
from db.repository import get_latest_weather_time


HOURLY_FIELDS = (
    "temperature_2m,"
    "relative_humidity_2m,"
    "pressure_msl,"
    "wind_speed_10m,"
    "wind_direction_10m,"
    "precipitation,"
    "cloudcover"
)

DISTRICT_COORDS = {
    "hoankiem": (21.0285, 105.8542),
    "caugiay": (21.0362, 105.7906),
    "badinh": (21.0358, 105.8142),
    "dongda": (21.0180, 105.8292),
    "haibatrung": (21.0059, 105.8608),
}


def _normalize_time(value: pd.Timestamp | datetime) -> datetime:
    timestamp = pd.Timestamp(value).to_pydatetime()
    if timestamp.tzinfo is not None:
        timestamp = timestamp.replace(tzinfo=None)
    return timestamp.replace(minute=0, second=0, microsecond=0)


def _fetch_forecast_hourly(lat: float, lon: float) -> dict:
    url = (
        "https://api.open-meteo.com/v1/forecast?"
        f"latitude={lat}&longitude={lon}"
        "&hourly="
        f"{HOURLY_FIELDS}"
        "&timezone=Asia/Ho_Chi_Minh"
    )
    response = requests.get(url, timeout=30)
    response.raise_for_status()
    return response.json()


def _fetch_archive_hourly(lat: float, lon: float, target_date: date) -> dict:
    url = (
        "https://archive-api.open-meteo.com/v1/archive?"
        f"latitude={lat}&longitude={lon}"
        f"&start_date={target_date:%Y-%m-%d}"
        f"&end_date={target_date:%Y-%m-%d}"
        "&hourly="
        f"{HOURLY_FIELDS}"
        "&timezone=Asia/Ho_Chi_Minh"
    )
    response = requests.get(url, timeout=30)
    response.raise_for_status()
    return response.json()


def _extract_hour_record(payload: dict, target_time: datetime) -> dict | None:
    target_label = target_time.strftime("%Y-%m-%dT%H:00")
    hourly = payload.get("hourly", {})
    times = hourly.get("time", [])

    for index, label in enumerate(times):
        if label == target_label:
            return {
                "time": label,
                "temperature": hourly["temperature_2m"][index],
                "humidity": hourly["relative_humidity_2m"][index],
                "pressure": hourly["pressure_msl"][index],
                "wind_speed": hourly["wind_speed_10m"][index],
                "wind_direction": hourly["wind_direction_10m"][index],
                "precipitation": hourly["precipitation"][index],
                "cloudcover": hourly["cloudcover"][index],
            }

    return None


def _resolve_coordinates(district_name: str) -> tuple[float, float] | None:
    normalized = "".join(character for character in str(district_name) if character.isalnum()).lower()
    return DISTRICT_COORDS.get(normalized)


def fetch_next_hour_weather(district_id: int | None = None) -> pd.DataFrame:
    districts_df = get_districts()
    if district_id is not None:
        districts_df = districts_df[districts_df["id"] == int(district_id)]

    rows: list[dict] = []
    for _, district in districts_df.iterrows():
        current_district_id = int(district["id"])
        district_name = str(district["name"])
        coords = _resolve_coordinates(district_name)
        if coords is None:
            print(f"[fetch_next_hour_weather] Skip district {district_name}: missing coordinates.")
            continue

        latest_time = get_latest_weather_time(current_district_id)
        if latest_time is None:
            print(f"[fetch_next_hour_weather] Skip district {district_name}: no latest weather time in DB.")
            continue

        latest_time = _normalize_time(latest_time)
        next_time = latest_time + timedelta(hours=1)
        lat, lon = coords

        try:
            if next_time.date() == datetime.now().date():
                payload = _fetch_forecast_hourly(lat, lon)
            else:
                payload = _fetch_archive_hourly(lat, lon, next_time.date())

            if "hourly" not in payload:
                print(f"[fetch_next_hour_weather] API returned no hourly data for {district_name} at {next_time}.")
                continue

            record = _extract_hour_record(payload, next_time)
            if record is None:
                print(f"[fetch_next_hour_weather] No API row for {district_name} at {next_time}.")
                continue

            rows.append(
                {
                    "district_id": current_district_id,
                    "district": district_name,
                    "latest_time": latest_time,
                    "next_time": next_time,
                    "hours_after_latest": round((next_time - latest_time).total_seconds() / 3600.0, 2),
                    **record,
                }
            )
        except Exception as exc:
            print(f"[fetch_next_hour_weather] Error district {district_name}: {exc}")

    df = pd.DataFrame(rows)
    if not df.empty:
        df["latest_time"] = pd.to_datetime(df["latest_time"])
        df["next_time"] = pd.to_datetime(df["next_time"])
    return df


def import_next_hour_weather_to_db(district_id: int | None = None) -> pd.DataFrame:
    df = fetch_next_hour_weather(district_id)
    if df.empty:
        return df

    conn = get_connection()
    inserted_rows = 0
    try:
        with conn.cursor() as cursor:
            for _, row in df.iterrows():
                weather_time = pd.Timestamp(row["next_time"]).to_pydatetime()
                district_value = int(row["district_id"])

                cursor.execute(
                    """
                    SELECT 1
                    FROM weather_data
                    WHERE time = %s AND district_id = %s
                    LIMIT 1
                    """,
                    (weather_time, district_value),
                )
                if cursor.fetchone():
                    continue

                cursor.execute(
                    """
                    INSERT INTO weather_data (
                        time,
                        district_id,
                        temperature,
                        humidity,
                        pressure,
                        wind_speed,
                        wind_direction,
                        precipitation,
                        cloudcover
                    ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                    """,
                    (
                        weather_time,
                        district_value,
                        float(row["temperature"]),
                        float(row["humidity"]),
                        float(row["pressure"]),
                        float(row["wind_speed"]),
                        float(row["wind_direction"]),
                        float(row["precipitation"]),
                        float(row["cloudcover"]),
                    ),
                )
                inserted_rows += 1

        conn.commit()
    finally:
        conn.close()

    print(f"[fetch_next_hour_weather] Inserted {inserted_rows} rows into weather_data.")
    return df


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--district-id", type=int, default=None)
    args = parser.parse_args()

    df = import_next_hour_weather_to_db(args.district_id)
    if df.empty:
        if args.district_id is None:
            print("No next-hour weather rows found.")
        else:
            print(f"No next-hour weather row found for district {args.district_id}.")
        return

    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
