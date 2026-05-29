import os
import sys

import pandas as pd
import psycopg2

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import DB_CONFIG
from db.repository import upsert_best_model

def sync_best_models():
	with psycopg2.connect(**DB_CONFIG) as conn:
		df = pd.read_sql("SELECT model_name, district_id, mae, rmse, evaluated_at FROM model_metrics", conn)

	if df.empty:
		print("No model metrics available.")
		return pd.DataFrame()

	best_rows = []
	for district_id, district_group in df.groupby("district_id"):
		# Fix BUG-16: bỏ các rows có mae=NULL trước khi sort
		valid_group = district_group[district_group["mae"].notna()]
		if valid_group.empty:
			print(f"No valid metrics for district {district_id}, skipping.")
			continue
		best_row = valid_group.sort_values(["mae", "rmse", "evaluated_at"]).iloc[0]
		upsert_best_model(
			int(district_id),
			best_row["model_name"],
			float(best_row["mae"]),
			float(best_row["rmse"]) if pd.notna(best_row["rmse"]) else None,
		)
		best_rows.append(best_row)

	best_df = pd.DataFrame(best_rows)
	print(best_df)
	return best_df


if __name__ == "__main__":
	sync_best_models()