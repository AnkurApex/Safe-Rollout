import argparse
import os
import random
import time

import pandas as pd
import requests

URL = os.getenv("URL", "http://127.0.0.1:8000")
FEATURES = ["distance_km", "prep_time_min", "traffic_level", "is_rain", "items", "hour"]

parser = argparse.ArgumentParser()
parser.add_argument("--n", type=int, default=1000, help="number of requests")
parser.add_argument("--users", type=int, default=500, help="distinct users")
parser.add_argument("--delay", type=float, default=0.0, help="seconds between requests")
parser.add_argument("--seed", type=int, default=7)
parser.add_argument("--label-delay", type=float, default=0.0,
                    help="seconds before the true delivery time is reported")
args = parser.parse_args()

random.seed(args.seed)
test = pd.read_csv("data/test.csv").sample(args.n, replace=True, random_state=args.seed)

session = requests.Session()
served = {"v1": 0, "v2": 0}
errors = 0
start = time.time()
pending = []


def flush(force=False):
    now = time.time()
    while pending and (force or pending[0][0] <= now):
        _, rid, actual = pending.pop(0)
        session.post(f"{URL}/label", json={"request_id": rid, "actual": actual}, timeout=5)


for i, (_, row) in enumerate(test.iterrows(), start=1):
    payload = {f: row[f].item() for f in FEATURES}
    payload["user_id"] = f"user_{random.randint(1, args.users)}"
    actual = float(row["delivery_time_min"])
    if not args.label_delay:
        payload["actual"] = actual                      # instant label, as before
    try:
        r = session.post(f"{URL}/predict", json=payload, timeout=5)
        r.raise_for_status()
        served[r.json()["served_by"]] += 1
        if args.label_delay and r.json().get("request_id") is not None:
            pending.append((time.time() + args.label_delay, r.json()["request_id"], actual))
    except Exception:
        errors += 1
    flush()
    if args.delay:
        time.sleep(args.delay)

if args.label_delay:
    time.sleep(args.label_delay)
    flush(force=True)

secs = time.time() - start
print(f"sent {args.n} requests in {secs:.1f}s ({args.n / secs:.0f} req/s)")
print("served:", served, "| errors:", errors)

