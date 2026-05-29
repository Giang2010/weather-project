import pandas as pd

from config import DB_CONFIG
from db.repository import get_engine


def load_data(since=None, until=None, district_id=None, limit=None):
    query = """
    SELECT
        w.time,
        w.district_id,
        d.name as district,
        w.temperature,
        w.humidity,
        w.pressure,
        w.wind_speed,
        w.wind_direction,
        w.precipitation,
        w.cloudcover
    FROM weather_data w
    JOIN districts d ON w.district_id = d.id
    """

    conditions = []
    params = []

    if since is not None:
        conditions.append("w.time >= %s")
        params.append(pd.Timestamp(since).to_pydatetime())

    if until is not None:
        conditions.append("w.time <= %s")
        params.append(pd.Timestamp(until).to_pydatetime())

    if district_id is not None:
        conditions.append("w.district_id = %s")
        params.append(district_id)

    if conditions:
        query += " WHERE " + " AND ".join(conditions)

    query += " ORDER BY w.time"

    if limit is not None:
        query += " LIMIT %s"
        params.append(limit)

    engine = get_engine()
    df = pd.read_sql(query, engine, params=tuple(params) if params else None)

    df["time"] = pd.to_datetime(df["time"])

    return df