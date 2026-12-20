import pandas as pd
import mlflow
import mlflow.sklearn
from mlflow.tracking import MlflowClient
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error

mlflow.set_tracking_uri("sqlite:///mlflow.db")   # the registry needs a database backend
mlflow.set_experiment("delivery-time")

MODEL_NAME = "delivery_time_model"
FEATURES = ["distance_km", "prep_time_min", "traffic_level", "is_rain", "items", "hour"]
TARGET = "delivery_time_min"

train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")
heavy = test[test.traffic_level == 2]          # a "slice" to check later

def run(run_name, model, train_df, note):
    with mlflow.start_run(run_name=run_name):
        model.fit(train_df[FEATURES], train_df[TARGET])
        mae = mean_absolute_error(test[TARGET], model.predict(test[FEATURES]))
        mae_heavy = mean_absolute_error(heavy[TARGET], model.predict(heavy[FEATURES]))

        mlflow.log_param("model_type", type(model).__name__)
        mlflow.log_param("train_rows", len(train_df))
        mlflow.set_tag("note", note)
        mlflow.log_metric("mae_test", mae)
        mlflow.log_metric("mae_heavy_traffic", mae_heavy)

        mlflow.sklearn.log_model(
            model,
            name="model",
            registered_model_name=MODEL_NAME,          # creates a new version each time
            input_example=train_df[FEATURES].head(3),
            skops_trusted_types=["sklearn.tree._tree.Tree"],
        )
        print(f"{run_name}: MAE={mae:.2f} min | heavy-traffic MAE={mae_heavy:.2f} min")

# v1: simple, current production model
run("v1-linear", LinearRegression(), train, "current production model")

# v2-good: smarter model, learns the traffic x distance pattern
run("v2-good-gbm", GradientBoostingRegressor(random_state=0), train, "good candidate")

# v2-bad: trained only on easy conditions (light traffic, no rain), so it breaks in real life
easy = train[(train.traffic_level == 0) & (train.is_rain == 0)]
run("v2-bad-narrow", GradientBoostingRegressor(random_state=0), easy,
    "bad candidate: only saw easy conditions")

# Give the versions friendly names (aliases)
client = MlflowClient()
client.set_registered_model_alias(MODEL_NAME, "champion", 1)       # v1
client.set_registered_model_alias(MODEL_NAME, "candidate", 2)      # v2-good
client.set_registered_model_alias(MODEL_NAME, "bad-candidate", 3)  # v2-bad
print("Aliases set.")

