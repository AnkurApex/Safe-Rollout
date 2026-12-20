import pandas as pd
import mlflow.sklearn

mlflow.set_tracking_uri("sqlite:///mlflow.db")
sample = pd.read_csv("data/test.csv").head(3)
features = ["distance_km", "prep_time_min", "traffic_level", "is_rain", "items", "hour"]

for alias in ["champion", "candidate", "bad-candidate"]:
    model = mlflow.sklearn.load_model(f"models:/delivery_time_model@{alias}")
    print(alias, model.predict(sample[features]).round(1))
print("actual", sample["delivery_time_min"].values)

