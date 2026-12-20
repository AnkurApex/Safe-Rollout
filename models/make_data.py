import numpy as np
import pandas as pd

def make_data(n=20000, seed=42):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "distance_km":   rng.uniform(0.5, 12, n).round(2),
        "prep_time_min": rng.uniform(5, 25, n).round(1),
        "traffic_level": rng.choice([0, 1, 2], n, p=[0.4, 0.4, 0.2]),  # 0 light, 2 heavy
        "is_rain":       rng.choice([0, 1], n, p=[0.8, 0.2]),
        "items":         rng.integers(1, 8, n),
        "hour":          rng.integers(10, 23, n),
    })
    noise = rng.normal(0, 2.5, n)
    df["delivery_time_min"] = (
        8
        + 0.9 * df.prep_time_min
        + 2.2 * df.distance_km
        + 6.0 * df.traffic_level
        + 0.8 * df.traffic_level * df.distance_km   # heavy traffic hurts long trips more
        + 3.0 * df.is_rain
        + 0.5 * df["items"]
        + noise
    ).round(1)
    return df

if __name__ == "__main__":
    df = make_data()
    df = df.sample(frac=1, random_state=1).reset_index(drop=True)
    split = int(len(df) * 0.7)
    df.iloc[:split].to_csv("data/train.csv", index=False)
    df.iloc[split:].to_csv("data/test.csv", index=False)
    print("train:", split, "test:", len(df) - split)

