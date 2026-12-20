import pandas as pd
import mlflow
import mlflow.sklearn
from mlflow.tracking import MlflowClient
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error

mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("delivery-time")
NAME = "delivery_time_model"
FEATURES = ["distance_km", "prep_time_min", "traffic_level", "is_rain", "items", "hour"]
TARGET = "delivery_time_min"

train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")
rain_test = test[test.is_rain == 1]

# A model that has NEVER seen a rainy delivery
dry = train[train.is_rain == 0]
model = GradientBoostingRegressor(random_state=0).fit(dry[FEATURES], dry[TARGET])

v1 = mlflow.sklearn.load_model(f"models:/{NAME}@champion")
for label, m in [("v1", v1), ("silent v2", model)]:
    print(f"{label}: overall MAE={mean_absolute_error(test[TARGET], m.predict(test[FEATURES])):.2f}"
          f" | rain-only MAE={mean_absolute_error(rain_test[TARGET], m.predict(rain_test[FEATURES])):.2f}")

with mlflow.start_run(run_name="v2-silent-no-rain"):
    mlflow.set_tag("note", "never saw rain: looks fine overall, fails in rain")
    mlflow.sklearn.log_model(
        model, name="model", registered_model_name=NAME,
        input_example=train[FEATURES].head(3),
        skops_trusted_types=["sklearn.tree._tree.Tree"],   # same fix you used in train.py
    )

client = MlflowClient()
latest = max(int(v.version) for v in client.search_model_versions(f"name='{NAME}'"))
client.set_registered_model_alias(NAME, "silent-candidate", latest)
print("registered version", latest, "as silent-candidate")

