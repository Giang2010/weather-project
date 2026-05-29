import requests
import json
import time
import argparse
from datetime import datetime, timedelta
import os
import sys
from confluent_kafka import Producer

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from db.repository import get_district_id_by_name, get_latest_weather_time

# ==============================
# CONFIG
# ==============================
KAFKA_TOPIC = "weather_topic"
KAFKA_SERVER = os.getenv("KAFKA_SERVER", os.getenv("KAFKA_BOOTSTRAP_SERVERS", "host.docker.internal:9092"))
DEFAULT_START_DATE = datetime(2024, 1, 1)  # Backfill từ ngày này nếu DB trống

HOURLY_FIELDS = (
    "temperature_2m,"
    "relative_humidity_2m,"
    "pressure_msl,"
    "wind_speed_10m,"
    "wind_direction_10m,"
    "precipitation,"
    "cloudcover"
)

# ==============================
# KAFKA
# ==============================
producer = Producer({'bootstrap.servers': KAFKA_SERVER})

def send_data(data):
    producer.produce(KAFKA_TOPIC, json.dumps(data))
    # Không flush ở đây — flush theo batch trong sync_missing_hours_for_district

# ==============================
# DISTRICTS
# ==============================
districts = {
    "HoanKiem": (21.0285, 105.8542),
    "CauGiay": (21.0362, 105.7906),
    "BaDinh": (21.0358, 105.8142),
    "DongDa": (21.0180, 105.8292),
    "HaiBaTrung": (21.0059, 105.8608)
}

# ==============================
# WAIT UNTIL NEXT HOUR
# ==============================
def wait_until_next_hour():
    now = datetime.now()
    next_hour = now.replace(minute=0, second=0, microsecond=0) + timedelta(hours=1)
    sleep_time = (next_hour - now).total_seconds()

    print(f"⏳ Sleep {int(sleep_time)}s → {next_hour}")
    time.sleep(sleep_time)

# ==============================
# FETCH HOURLY DATA
# ==============================
def fetch_forecast_hourly(lat, lon):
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


def fetch_archive_hourly(lat, lon, date_value):
    url = (
        "https://archive-api.open-meteo.com/v1/archive?"
        f"latitude={lat}&longitude={lon}"
        f"&start_date={date_value:%Y-%m-%d}"
        f"&end_date={date_value:%Y-%m-%d}"
        "&hourly="
        f"{HOURLY_FIELDS}"
        "&timezone=Asia/Ho_Chi_Minh"
    )
    response = requests.get(url, timeout=30)
    response.raise_for_status()
    return response.json()

# ==============================
# EXTRACT TARGET HOUR
# ==============================
def extract_hour_record(data, target_time):
    target_label = target_time.strftime("%Y-%m-%dT%H:00")
    times = data["hourly"]["time"]

    for i, t in enumerate(times):
        if t == target_label:
            return {
                "time": t,
                "temperature_2m": data["hourly"]["temperature_2m"][i],
                "relative_humidity_2m": data["hourly"]["relative_humidity_2m"][i],
                "pressure_msl": data["hourly"]["pressure_msl"][i],
                "wind_speed_10m": data["hourly"]["wind_speed_10m"][i],
                "wind_direction_10m": data["hourly"]["wind_direction_10m"][i],
                "precipitation": data["hourly"]["precipitation"][i],
                "cloudcover": data["hourly"]["cloudcover"][i]
            }

    return None


def get_missing_hours(district_name):
    district_id = get_district_id_by_name(district_name)
    if district_id is None:
        print(f"❌ Không tìm thấy district_id cho: {district_name}")
        return []

    latest_time = get_latest_weather_time(district_id)
    # Dùng naive local time nhất quán — DB cũng phải lưu local time (không có timezone)
    current_hour = datetime.now().replace(minute=0, second=0, microsecond=0)

    if latest_time is None:
        # Backfill từ DEFAULT_START_DATE thay vì chỉ 1 giờ hiện tại
        start = DEFAULT_START_DATE.replace(minute=0, second=0, microsecond=0)
    else:
        # Đảm bảo naive để so sánh được
        latest_time = latest_time.replace(tzinfo=None) if hasattr(latest_time, 'tzinfo') and latest_time.tzinfo else latest_time
        start = latest_time.replace(minute=0, second=0, microsecond=0) + timedelta(hours=1)

    if start > current_hour:
        return []

    missing_hours = []
    cursor = start
    while cursor <= current_hour:
        missing_hours.append(cursor)
        cursor += timedelta(hours=1)

    return missing_hours


def sync_missing_hours_for_district(district_name, lat, lon):
    missing_hours = get_missing_hours(district_name)
    if not missing_hours:
        print(f"✔ Không thiếu giờ nào: {district_name}")
        return

    print(f"🔎 {district_name} thiếu {len(missing_hours)} khung giờ, bắt đầu bù...")

    archive_cache = {}
    forecast_cache = None
    today = datetime.now().date()

    for target_time in missing_hours:
        target_date = target_time.date()

        try:
            if target_date == today:
                if forecast_cache is None:
                    forecast_cache = fetch_forecast_hourly(lat, lon)
                payload = forecast_cache
            else:
                if target_date not in archive_cache:
                    archive_cache[target_date] = fetch_archive_hourly(lat, lon, target_date)
                payload = archive_cache[target_date]

            if "hourly" not in payload:
                print(f"❌ API lỗi {district_name} tại {target_time}")
                continue

            record = extract_hour_record(payload, target_time)

            if record:
                record["district"] = district_name
                record["ingest_time"] = datetime.now().isoformat()
                send_data(record)
                print(f"✔ Backfilled: {district_name} - {record['time']}")
            else:
                print(f"❌ Không có data cho {district_name} tại {target_time}")

        except Exception as e:
            print(f"❌ Error backfill {district_name} {target_time}: {e}")

    # Flush 1 lần sau khi gửi xong toàn bộ batch cho district này
    producer.flush()


def run_producer_cycle() -> None:
    print("🚀 START PRODUCER CYCLE...")

    now = datetime.now()
    print(f"\n🕐 Sync at: {now}")

    for district_name, (lat, lon) in districts.items():
        try:
            sync_missing_hours_for_district(district_name, lat, lon)
        except Exception as e:
            print(f"❌ Error {district_name}: {e}")


def run_producer_loop() -> None:
    print("🚀 START PRODUCER...")

    while True:
        run_producer_cycle()
        wait_until_next_hour()

def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch and publish weather data to Kafka")
    parser.add_argument("--once", action="store_true", help="Run a single sync cycle and exit")
    args = parser.parse_args()

    if args.once:
        run_producer_cycle()
    else:
        run_producer_loop()


if __name__ == "__main__":
    main()