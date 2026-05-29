import pandas as pd
import psycopg2
from psycopg2.extras import execute_values

from config import DB_CONFIG

# ==============================
# CONFIG
# ==============================

CSV_FILE = "hanoi_weather_5_districts_1979_2025.csv"
BATCH_SIZE = 10000   # số dòng insert mỗi lần

# ==============================
# CONNECT DB
# ==============================

conn = psycopg2.connect(**DB_CONFIG)
cur = conn.cursor()

# ==============================
# LOAD DISTRICT MAP
# ==============================

cur.execute("SELECT id, name FROM districts")
rows = cur.fetchall()

# normalize name
def normalize(name):
    return name.lower().replace(" ", "")

district_map = {normalize(name): id for id, name in rows}

# ==============================
# READ CSV (CHUNK)
# ==============================

print("🚀 Start importing...")

chunk_iter = pd.read_csv(CSV_FILE, chunksize=BATCH_SIZE)

total_inserted = 0

for chunk_idx, df in enumerate(chunk_iter):
    print(f"📦 Processing chunk {chunk_idx + 1}...")

    # convert time
    df["time"] = pd.to_datetime(df["time"])

    # map district
    df["district_norm"] = df["district"].apply(normalize)
    df = df[df["district_norm"].isin(district_map.keys())]

    df["district_id"] = df["district_norm"].map(district_map)

    # select columns
    records = list(zip(
        df["time"],
        df["district_id"],
        df["temperature_2m"],
        df["relative_humidity_2m"],
        df["pressure_msl"],
        df["wind_speed_10m"],
        df["wind_direction_10m"],
        df["precipitation"],
        df["cloudcover"]
    ))

    # ==============================
    # BATCH INSERT
    # ==============================

    insert_query = """
        INSERT INTO weather_data (
            time, district_id,
            temperature, humidity, pressure,
            wind_speed, wind_direction,
            precipitation, cloudcover
        )
        VALUES %s
    """

    execute_values(cur, insert_query, records)

    conn.commit()

    total_inserted += len(records)
    print(f"✅ Inserted {total_inserted} rows")

# ==============================
# DONE
# ==============================

cur.close()
conn.close()

print(f"\n🎉 DONE! Total rows inserted: {total_inserted}")