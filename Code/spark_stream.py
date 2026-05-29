import os
import sys
import psycopg2
from pathlib import Path
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, create_map, from_json, lit, to_timestamp, when
from pyspark.sql.types import DoubleType, StringType, StructField, StructType
from itertools import chain

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import DB_CONFIG

# ====================== PLATFORM SETUP ======================
if os.name == "nt":
    hadoop_home = os.getenv("HADOOP_HOME", r"D:\hadoop")
    if os.path.isdir(hadoop_home):
        os.environ["HADOOP_HOME"] = hadoop_home
        hadoop_bin = os.path.join(hadoop_home, "bin")
        os.environ["PATH"] = hadoop_bin + os.pathsep + os.environ.get("PATH", "")

os.environ["PYSPARK_PYTHON"] = sys.executable
os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable

# checkpoint riêng cho streaming
checkpoint_dir = os.getenv(
    "SPARK_CHECKPOINT_DIR",
    r"D:\tmp\spark_checkpoint" if os.name == "nt" else "/tmp/spark_checkpoint",
)
Path(checkpoint_dir).mkdir(parents=True, exist_ok=True)

kafka_servers = os.getenv("KAFKA_SERVER", "kafka:9092")
kafka_starting_offsets = os.getenv("KAFKA_STARTING_OFFSETS", "latest")

# ====================== SPARK SESSION ======================
spark = SparkSession.builder \
    .appName("KafkaSparkStreaming") \
    .config("spark.sql.adaptive.enabled", "false") \
    .getOrCreate()

spark.sparkContext.setLogLevel("WARN")

conn = psycopg2.connect(**DB_CONFIG)
try:
    with conn.cursor() as cursor:
        cursor.execute("SELECT id, name FROM districts ORDER BY id")
        district_rows = cursor.fetchall()
finally:
    conn.close()

district_map = {name: district_id for district_id, name in district_rows}

# ====================== SCHEMA ======================
schema = StructType([
    StructField("time", StringType(), True),
    StructField("temperature_2m", DoubleType(), True),
    StructField("relative_humidity_2m", DoubleType(), True),   # Fix: DoubleType, API có thể trả float
    StructField("pressure_msl", DoubleType(), True),
    StructField("wind_speed_10m", DoubleType(), True),
    StructField("wind_direction_10m", DoubleType(), True),     # Fix: DoubleType
    StructField("precipitation", DoubleType(), True),
    StructField("cloudcover", DoubleType(), True),             # Fix: DoubleType
    StructField("district", StringType(), True),
    StructField("ingest_time", StringType(), True)
])

# ====================== READ FROM KAFKA ======================
df_kafka = spark.readStream \
    .format("kafka") \
    .option("kafka.bootstrap.servers", kafka_servers) \
    .option("subscribe", "weather_topic") \
    .option("startingOffsets", kafka_starting_offsets) \
    .load()

df_value = df_kafka.selectExpr("CAST(value AS STRING) as json_str")

df_json = df_value.select(
    from_json(col("json_str"), schema).alias("data")
).select("data.*")

district_id_expr = (
    when(col("district") == "HoanKiem", lit(district_map.get("HoanKiem")))
    .when(col("district") == "BaDinh", lit(district_map.get("BaDinh")))
    .when(col("district") == "CauGiay", lit(district_map.get("CauGiay")))
    .when(col("district") == "DongDa", lit(district_map.get("DongDa")))
    .when(col("district") == "HaiBaTrung", lit(district_map.get("HaiBaTrung")))
    .otherwise(lit(None))
)

df_json = (
    df_json
    .withColumn("time", to_timestamp(col("time")))
    .withColumn("district_id", district_id_expr)
    .withColumnRenamed("temperature_2m", "temperature")
    .withColumnRenamed("relative_humidity_2m", "humidity")
    .withColumnRenamed("pressure_msl", "pressure")
    .withColumnRenamed("wind_speed_10m", "wind_speed")
    .withColumnRenamed("wind_direction_10m", "wind_direction")
    .select(
        "time",
        "district_id",
        "temperature",
        "humidity",
        "pressure",
        "wind_speed",
        "wind_direction",
        "precipitation",
        "cloudcover",
    )
)

# ====================== WRITE TO POSTGRES ======================
def write_to_postgres(batch_df, batch_id):
    # Filter trước, chỉ count 1 lần sau
    batch_df = batch_df.filter(col("district_id").isNotNull())
    if batch_df.count() == 0:
        return

    batch_df.write \
        .format("jdbc") \
        .option("url", f"jdbc:postgresql://{DB_CONFIG['host']}:{DB_CONFIG.get('port', 5432)}/{DB_CONFIG['database']}") \
        .option("dbtable", "weather_data") \
        .option("user", DB_CONFIG["user"]) \
        .option("password", DB_CONFIG["password"]) \
        .option("driver", "org.postgresql.Driver") \
        .mode("append") \
        .save()

# ====================== START STREAM ======================
query = df_json.writeStream \
    .foreachBatch(write_to_postgres) \
    .outputMode("append") \
    .option("checkpointLocation", checkpoint_dir) \
    .start()

query.awaitTermination()