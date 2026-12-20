import json
import os
import sqlite3
from pathlib import Path

import pandas as pd
import requests
import streamlit as st

API = os.getenv("API_URL", "http://127.0.0.1:8000")
st.set_page_config(page_title="Safe Model Rollout", layout="wide")
st.title("Safe Model Rollout Platform")


def load(sql):
    con = sqlite3.connect("metrics.db")
    try:
        return pd.read_sql(sql, con)
    finally:
        con.close()


def send(command):
    Path("override.json").write_text(json.dumps({"command": command}))


@st.fragment(run_every=3)
def live():
    try:
        cfg = requests.get(f"{API}/config", timeout=2).json()
    except Exception:
        cfg = {"mode": "router offline", "v2_percent": 0}

    c1, c2, c3 = st.columns(3)
    c1.metric("Mode", cfg["mode"])
    c2.metric("Traffic to v2", f"{cfg['v2_percent']}%" if cfg["mode"] == "canary" else "0%")

    ev = load("SELECT ts, stage, action, reason FROM events ORDER BY id DESC LIMIT 15")
    c3.metric("Last event", ev.action.iloc[0] if len(ev) else "none")

    # Controls
    b1, b2, b3 = st.columns(3)
    if b1.button("Rollback now", type="primary"):
        requests.post(f"{API}/config", json={"mode": "off", "v2_percent": 0}, timeout=2)
        send("rollback")
    if b2.button("Pause rollout"):
        send("pause")
    if b3.button("Resume"):
        send("none")

    df = load("SELECT * FROM requests ORDER BY id DESC LIMIT 3000").iloc[::-1]
    if df.empty:
        st.info("No traffic yet. Start the simulator.")
        return

    st.subheader("v1 vs v2, side by side")
    both = df.dropna(subset=["pred_v2", "actual"]).copy()
    if len(both):
        both["err_v1"] = (both.pred_v1 - both.actual).abs()
        both["err_v2"] = (both.pred_v2 - both.actual).abs()
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("MAE v1 (min)", f"{both.err_v1.mean():.2f}")
        m2.metric("MAE v2 (min)", f"{both.err_v2.mean():.2f}",
                  f"{(both.err_v2.mean() / both.err_v1.mean() - 1) * 100:+.1f}%", delta_color="inverse")
        m3.metric("p95 latency v1 / v2 (ms)",
                  f"{both.lat_v1_ms.quantile(.95):.1f} / {both.lat_v2_ms.quantile(.95):.1f}")
        m4.metric("Mean disagreement (min)", f"{both.disagreement.mean():.2f}")

        st.caption("Rolling error (last 100 requests where both models ran)")
        roll = pd.DataFrame({"v1": both.err_v1.rolling(100).mean(),
                             "v2": both.err_v2.rolling(100).mean()}).dropna()
        st.line_chart(roll.reset_index(drop=True))

        st.subheader("Slice check: v2 vs v1 error")
        rows = []
        for name, mask in {"rain": both.is_rain == 1, "heavy traffic": both.traffic_level == 2,
                           "long distance": both.distance_km >= 8}.items():
            s = both[mask]
            if len(s) >= 30:
                rows.append({"slice": name, "n": len(s), "MAE v1": round(s.err_v1.mean(), 2),
                             "MAE v2": round(s.err_v2.mean(), 2),
                             "change %": round((s.err_v2.mean() / s.err_v1.mean() - 1) * 100, 1)})
        st.dataframe(pd.DataFrame(rows), use_container_width=True)

    st.subheader("Traffic split (last 3000 requests)")
    split = df.assign(mode_served=df["mode"] + " / " + df["served"]).mode_served.value_counts()
    st.bar_chart(split)

    st.subheader("Rollout timeline")
    ev["time"] = pd.to_datetime(ev.ts, unit="s")
    st.dataframe(ev[["time", "stage", "action", "reason"]], use_container_width=True)


live()

