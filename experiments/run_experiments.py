import numpy as np
import pandas as pd
import mlflow
import mlflow.sklearn

from engine.evaluate import evaluate, load_rules
from models.make_data import make_data

mlflow.set_tracking_uri("sqlite:///mlflow.db")
NAME = "delivery_time_model"
FEATURES = ["distance_km", "prep_time_min", "traffic_level", "is_rain", "items", "hour"]

RUNS = 300            # runs per scenario per config
WINDOW_REQ = 500      # total requests arriving per check window (about 3 s at ~160 req/s)
MAX_WINDOWS = 200     # safety cap per stage

# Fresh traffic pool, different seed from training/test data
pool = make_data(n=50000, seed=99)
actual = pool["delivery_time_min"].values


def predict(alias):
    model = mlflow.sklearn.load_model(f"models:/{NAME}@{alias}")
    return model.predict(pool[FEATURES])


p1 = predict("champion")
p_good = predict("candidate")
p_bad = predict("bad-candidate")
p_silent = predict("silent-candidate")

z = np.random.default_rng(0).standard_normal(len(p1))


def mae(p):
    return np.abs(p - actual).mean()


def noisy_v1(target_pct):
    """v1 predictions plus noise, calibrated so MAE is target_pct % worse than v1."""
    lo, hi = 0.0, 20.0
    for _ in range(40):
        mid = (lo + hi) / 2
        change = (mae(p1 + mid * z) / mae(p1) - 1) * 100
        lo, hi = (mid, hi) if change < target_pct else (lo, mid)
    return p1 + ((lo + hi) / 2) * z


SCENARIOS = {
    "good": p_good,
    "silent": p_silent,
    "bad": p_bad,
}
EXPECT_ROLLBACK = {"good": False, "silent": True, "bad": True}


def simulate_run(p2, rules, rng):
    """Mimics controller.py: same stages, same HOLD/OK/BAD counters, same evaluate()."""
    windows, exposed = 0, 0
    for pct in rules["stages"]:
        parts, ok, bad = [], 0, 0
        for _ in range(MAX_WINDOWS):
            windows += 1
            k = rng.binomial(WINDOW_REQ, pct / 100)       # requests that went to v2
            exposed += k
            idx = rng.integers(0, len(actual), k)
            parts.append(pd.DataFrame({
                "pred_v1": p1[idx], "pred_v2": p2[idx], "actual": actual[idx],
                "is_rain": pool["is_rain"].values[idx],
                "traffic_level": pool["traffic_level"].values[idx],
                "distance_km": pool["distance_km"].values[idx],
                "lat_v1_ms": rng.lognormal(0, 0.3, k),     # synthetic: same for both models
                "lat_v2_ms": rng.lognormal(0, 0.3, k),
            }))
            df = pd.concat(parts, ignore_index=True)
            df["disagreement"] = (df.pred_v1 - df.pred_v2).abs()
            verdict, _, _ = evaluate(df, rules)
            if verdict == "BAD":
                bad, ok = bad + 1, 0
            elif verdict == "OK":
                ok, bad = ok + 1, 0
            if bad >= rules["confirm_windows"]:
                return "rollback", windows, exposed, pct
            if ok >= rules["confirm_windows"]:
                break
    return "promoted", windows, exposed, 100


if __name__ == "__main__":
    base_rules = load_rules()
    rows = []
    for slice_min in (30, 60, 100):
        rules = dict(base_rules, min_slice_samples=slice_min)
        for name, p2 in SCENARIOS.items():
            for run in range(RUNS):
                rng = np.random.default_rng(run * 1000 + slice_min)
                outcome, windows, exposed, stage = simulate_run(p2, rules, rng)
                rows.append(dict(min_slice_samples=slice_min, scenario=name,
                                 run=run, outcome=outcome, windows=windows,
                                 v2_requests_exposed=exposed, stage=stage))

    res = pd.DataFrame(rows)
    res.to_csv("experiments/raw_results.csv", index=False)

    out = []
    for (sm, sc), g in res.groupby(["min_slice_samples", "scenario"], sort=False):
        rb = g[g.outcome == "rollback"]
        rate = len(rb) / len(g) * 100
        expected = EXPECT_ROLLBACK[sc]
        out.append({
            "min_slice_samples": sm, "scenario": sc,
            "should_rollback": expected,
            "rollback_%": round(rate, 1),
            "wrong_decision_%": round((100 - rate) if expected else rate, 1),
            "median_stage": rb.stage.median() if len(rb) else None,
            "median_windows": rb.windows.median() if len(rb) else None,
            "median_v2_req_exposed": rb.v2_requests_exposed.median() if len(rb) else None,
        })
    summary = pd.DataFrame(out)
    summary.to_csv("experiments/summary.csv", index=False)
    print(summary.to_string(index=False))

