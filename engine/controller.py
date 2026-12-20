import json
import os
import time
from pathlib import Path

import requests

from engine.evaluate import evaluate, load_rules
from metrics.db import fetch_v2_rows, init_db, insert_event

API = os.getenv("API_URL", "http://127.0.0.1:8000")
OVERRIDE_PATH = Path("override.json")


def read_override() -> str:
    try:
        return json.loads(OVERRIDE_PATH.read_text()).get("command", "none")
    except Exception:
        return "none"


def clear_override():
    OVERRIDE_PATH.write_text(json.dumps({"command": "none"}))


def step(verdict, ok, bad, confirm):
    """Returns (action, ok, bad). HOLD changes nothing."""
    if verdict == "BAD":
        ok, bad = 0, bad + 1
    elif verdict == "OK":
        ok, bad = ok + 1, 0
    action = "rollback" if bad >= confirm else "pass" if ok >= confirm else "wait"
    return action, ok, bad


def set_split(mode: str, pct: int):
    requests.post(f"{API}/config", json={"mode": mode, "v2_percent": pct}, timeout=5).raise_for_status()


def log(stage, action, reason=""):
    print(f"[stage {stage}%] {action} {reason}")
    insert_event(stage, action, reason)


def run():
    init_db()
    clear_override()
    rules = load_rules()
    t_start = time.time()
    for pct in rules["stages"]:
        set_split("canary", pct)
        stage_start = time.time()
        log(pct, "STAGE_STARTED")
        ok = bad = 0
        while True:
            time.sleep(rules["check_every_seconds"])
            cmd = read_override()
            if cmd == "rollback":
                set_split("off", 0)
                log(pct, "MANUAL_ROLLBACK", "operator override")
                return
            if cmd == "pause":
                print("  paused by operator")
                continue
            verdict, reasons, stats = evaluate(fetch_v2_rows(stage_start), rules)
            print(f"  check: {verdict} {stats}")
            action, ok, bad = step(verdict, ok, bad, rules["confirm_windows"])
            if action == "rollback":
                set_split("off", 0)        # v2 gets no traffic and is not even run
                log(pct, "ROLLBACK", "; ".join(reasons))
                print(f"Rolled back after {time.time() - t_start:.1f}s")
                return
            if action == "pass":
                log(pct, "STAGE_PASSED", str(stats))
                break
    log(100, "PROMOTED", f"full rollout after {time.time() - t_start:.1f}s")


if __name__ == "__main__":
    run()

