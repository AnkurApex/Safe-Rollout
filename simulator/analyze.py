import sqlite3

import pandas as pd

df = pd.read_sql("SELECT * FROM requests", sqlite3.connect("metrics.db"))
print("requests logged:", len(df))
print(df.groupby(["mode", "served"]).size(), "\n")

both = df.dropna(subset=["pred_v2", "actual"]).copy()
both["err_v1"] = (both.pred_v1 - both.actual).abs()
both["err_v2"] = (both.pred_v2 - both.actual).abs()

print(f"Rows where both models predicted: {len(both)}")
print(f"MAE v1: {both.err_v1.mean():.2f} min")
print(f"MAE v2: {both.err_v2.mean():.2f} min")
print(f"v2 vs v1: {(both.err_v2.mean() / both.err_v1.mean() - 1) * 100:+.1f}%")
print(f"Mean disagreement: {both.disagreement.mean():.2f} min")

warm = df.iloc[10:]   # skip warm-up requests
print(f"p95 latency v1: {warm.lat_v1_ms.quantile(0.95):.1f} ms")
print(f"p95 latency v2: {warm.lat_v2_ms.dropna().quantile(0.95):.1f} ms")

