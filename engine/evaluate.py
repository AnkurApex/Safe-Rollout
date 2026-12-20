import operator
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

OPS = {"==": operator.eq, ">=": operator.ge, "<=": operator.le,
       ">": operator.gt, "<": operator.lt}


def load_rules(path=None) -> dict:
    path = path or str(Path(__file__).parent / "rules.yaml")
    with open(path) as f:
        return yaml.safe_load(f)


def psi(expected, actual, bins=10) -> float:
    """Population Stability Index: how different are two sets of predictions?
    Under 0.1 is stable, 0.1 to 0.25 is a moderate shift, over 0.25 is a large shift."""
    edges = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    e = np.histogram(expected, edges)[0] / len(expected)
    a = np.histogram(actual, edges)[0] / len(actual)
    e, a = np.clip(e, 1e-4, None), np.clip(a, 1e-4, None)
    return float(np.sum((a - e) * np.log(a / e)))


def evaluate(df: pd.DataFrame, rules: dict):
    """df = rows served by v2 in the current stage. Returns (HOLD | OK | BAD, reasons, stats)."""
    n = len(df)
    if n < rules["min_samples"]:
        return "HOLD", [f"only {n}/{rules['min_samples']} samples"], {"n": n}

    stats, bad = {"n": n}, []
    lab = df.dropna(subset=["actual"])
    stats["labeled"] = len(lab)
    labels_ready = len(lab) >= rules["min_samples"]

    if labels_ready:
        # 1. Overall quality, paired on the same requests
        mae1 = (lab.pred_v1 - lab.actual).abs().mean()
        mae2 = (lab.pred_v2 - lab.actual).abs().mean()
        worse = (mae2 / mae1 - 1) * 100
        stats.update(mae_v1=round(mae1, 2), mae_v2=round(mae2, 2), error_change_pct=round(worse, 1))
        if worse > rules["max_error_increase_pct"]:
            bad.append(f"error {worse:+.1f}% worse (limit {rules['max_error_increase_pct']}%)")

        # 2. Slice quality: is v2 much worse for one group?
        for s in rules.get("slices", []):
            if s["column"] not in lab.columns:
                continue
            sub = lab[OPS[s["op"]](lab[s["column"]], s["value"])]
            if len(sub) < rules.get("min_slice_samples", 60):
                continue
            m1 = (sub.pred_v1 - sub.actual).abs().mean()
            m2 = (sub.pred_v2 - sub.actual).abs().mean()
            change = (m2 / m1 - 1) * 100
            stats[f"{s['name']}_change_pct"] = round(change, 1)
            if change > rules.get("max_slice_error_increase_pct", 20):
                bad.append(f"slice '{s['name']}' error {change:+.1f}% worse (n={len(sub)})")

    # 3. Latency (relative AND absolute gap)
    p1, p2 = df.lat_v1_ms.quantile(0.95), df.lat_v2_ms.quantile(0.95)
    stats.update(p95_v1_ms=round(p1, 1), p95_v2_ms=round(p2, 1))
    if (p2 > p1 * (1 + rules["max_p95_latency_increase_pct"] / 100)
            and p2 - p1 > rules["min_latency_gap_ms"]):
        bad.append(f"p95 latency {p2:.1f} ms vs {p1:.1f} ms")

    # 4. Disagreement (works without labels)
    dis = df.disagreement.mean()
    stats["mean_disagreement"] = round(dis, 2)
    if dis > rules["max_mean_disagreement_min"]:
        bad.append(f"disagreement {dis:.1f} min (limit {rules['max_mean_disagreement_min']})")

    # 5. Distribution shift of predictions (works without labels)
    score = psi(df.pred_v1.values, df.pred_v2.values)
    stats["psi"] = round(score, 3)
    if score > rules.get("max_psi", 0.25):
        bad.append(f"prediction shift PSI {score:.2f} (limit {rules.get('max_psi', 0.25)})")

    if bad:
        return "BAD", bad, stats
    if rules.get("require_labels", True) and not labels_ready:
        return "HOLD", [f"waiting for labels ({len(lab)}/{rules['min_samples']})"], stats
    return "OK", [], stats
