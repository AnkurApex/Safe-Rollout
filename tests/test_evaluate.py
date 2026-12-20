import numpy as np
import pandas as pd

from engine.evaluate import evaluate, psi

RULES = dict(
    min_samples=100, confirm_windows=2, max_error_increase_pct=10,
    max_p95_latency_increase_pct=20, min_latency_gap_ms=5, max_mean_disagreement_min=5,
    require_labels=True, max_psi=0.25, min_slice_samples=30, max_slice_error_increase_pct=20,
    slices=[{"name": "rain", "column": "is_rain", "op": "==", "value": 1}],
)


def make_df(n=400, sd2=1.5, rain_bias2=0.0, labeled=True, shift2=0.0, seed=0):
    rng = np.random.default_rng(seed)
    actual = rng.uniform(20, 60, n)
    is_rain = (rng.random(n) < 0.15).astype(int)
    p1 = actual + rng.normal(0, 2.5, n)                     # v1 error sd 2.5
    p2 = actual + rng.normal(0, sd2, n) + rain_bias2 * is_rain + shift2
    df = pd.DataFrame({
        "pred_v1": p1, "pred_v2": p2, "actual": actual if labeled else np.nan,
        "is_rain": is_rain,
        "lat_v1_ms": rng.lognormal(0, 0.3, n), "lat_v2_ms": rng.lognormal(0, 0.3, n),
    })
    df["disagreement"] = (df.pred_v1 - df.pred_v2).abs()
    return df


def test_hold_when_too_few_samples():
    assert evaluate(make_df(n=50), RULES)[0] == "HOLD"


def test_ok_for_better_model():
    assert evaluate(make_df(sd2=1.5), RULES)[0] == "OK"


def test_bad_for_clearly_worse_model():
    verdict, reasons, _ = evaluate(make_df(sd2=7.0), RULES)
    assert verdict == "BAD" and any("error" in r for r in reasons)


def test_slice_check_catches_silent_failure():
    df = make_df(sd2=1.5, rain_bias2=-3.0)               # fine overall, bad in rain
    verdict, reasons, _ = evaluate(df, RULES)
    assert verdict == "BAD" and any("rain" in r for r in reasons)
    # With slice checks switched off, the same model slips through
    assert evaluate(df, dict(RULES, slices=[]))[0] == "OK"


def test_holds_instead_of_promoting_without_labels():
    verdict, reasons, _ = evaluate(make_df(labeled=False), RULES)
    assert verdict == "HOLD" and "labels" in reasons[0]


def test_can_still_roll_back_without_labels():
    verdict, _, _ = evaluate(make_df(labeled=False, shift2=12.0), RULES)
    assert verdict == "BAD"


def test_psi():
    x = np.random.default_rng(1).normal(40, 8, 2000)
    assert psi(x, x) < 0.01
    assert psi(x, x + 15) > 0.25

