"""
streamlit_app.py
----------------
Streamlit dashboard for P2: Volatility Regime Classifier.
Requires the FastAPI backend to be running:
    uvicorn app:app --reload

Run:
    streamlit run streamlit_app.py
"""

from __future__ import annotations

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
import streamlit_app as st

st.set_page_config(page_title="Volatility Regime Classifier", layout="wide")
st.title("📈 Volatility Regime Classifier — Nifty 50 & Bank Nifty")

API = "http://127.0.0.1:8000"

REGIME_COLORS = {0: "#2ecc71", 1: "#f39c12", 2: "#e74c3c"}
REGIME_LABELS = {0: "🟢 Low Vol",  1: "🟡 Medium Vol", 2: "🔴 High Vol"}
POSITION_MAP  = {0: "1.0x Long",   1: "0.5x Long",     2: "0.0x (Cash)"}

DARK_BG   = "#0e1117"
DARK_AXES = "#1a1a2e"

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
st.sidebar.header("Settings")
asset  = st.sidebar.selectbox(
    "Asset", ["nifty", "banknifty"],
    format_func=lambda x: "Nifty 50" if x == "nifty" else "Bank Nifty",
)
last_n = st.sidebar.slider("Days of history", 60, 500, 252)

# ---------------------------------------------------------------------------
# Current regime cards
# ---------------------------------------------------------------------------
st.subheader("Current Regime")
try:
    res  = requests.get(f"{API}/regime/current", timeout=5).json()
    col1, col2 = st.columns(2)
    for col, name, label in [(col1, "nifty", "Nifty 50"), (col2, "banknifty", "Bank Nifty")]:
        with col:
            d = res.get(name, {})
            r = d.get("regime", 1)
            st.metric(label, REGIME_LABELS[r])
            st.caption(
                f"Realized Vol: {d.get('realized_vol_21', 0) * 100:.1f}%  |  "
                f"GARCH Vol: {d.get('garch_vol', 0) * 100:.1f}%"
            )
            st.caption(f"Recommended Position: **{POSITION_MAP[r]}**")
except Exception as exc:
    st.warning(f"API not reachable ({exc}). Run: `uvicorn app:app --reload`")

st.divider()

# ---------------------------------------------------------------------------
# Historical regime charts
# ---------------------------------------------------------------------------
asset_label = "Nifty 50" if asset == "nifty" else "Bank Nifty"
st.subheader(f"{asset_label} — Regime History")

try:
    history = requests.get(
        f"{API}/regime/history", params={"asset": asset, "last_n": last_n}, timeout=10
    ).json()
    df = pd.DataFrame(history)
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.set_index("Date")

    fig, axes = plt.subplots(3, 1, figsize=(13, 10), facecolor=DARK_BG)
    for ax in axes:
        ax.set_facecolor(DARK_BG)
        ax.tick_params(colors="white")
        ax.yaxis.label.set_color("white")
        ax.title.set_color("white")
        for spine in ax.spines.values():
            spine.set_edgecolor("#444")

    # Panel 1 — Price with regime colour bands
    ax = axes[0]
    ax.plot(df.index, df["close"], color="#a8dadc", linewidth=0.9)
    prev_r, start = df["regime"].iloc[0], df.index[0]
    for i, (date, row) in enumerate(df.iterrows()):
        if row["regime"] != prev_r or i == len(df) - 1:
            ax.axvspan(start, date, alpha=0.2, color=REGIME_COLORS[int(prev_r)])
            prev_r, start = row["regime"], date
    patches = [
        mpatches.Patch(color=REGIME_COLORS[r], alpha=0.5, label=REGIME_LABELS[r])
        for r in range(3)
    ]
    ax.legend(handles=patches, fontsize=8, facecolor=DARK_AXES, labelcolor="white")
    ax.set_title("Price with Regime Bands")

    # Panel 2 — Realized vs GARCH vol
    ax = axes[1]
    ax.plot(df.index, df["realized_vol_21"] * 100, label="Realized Vol 21d",
            color="#48cae4", lw=0.9)
    ax.plot(df.index, df["garch_vol"] * 100, label="GARCH Vol",
            color="#f4a261", lw=0.9)
    ax.set_ylabel("Ann. Volatility %")
    ax.set_title("Realized vs GARCH Volatility")
    ax.legend(fontsize=8, facecolor=DARK_AXES, labelcolor="white")

    # Panel 3 — Equity curves
    ax = axes[2]
    ax.plot(df.index, df["strat_equity"], label="Regime Strategy",
            color="#52b788", lw=1.2)
    ax.plot(df.index, df["bh_equity"], label="Buy & Hold",
            color="#e63946", lw=1.2, ls="--")
    ax.set_title("Equity Curve")
    ax.legend(fontsize=8, facecolor=DARK_AXES, labelcolor="white")

    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

except Exception as exc:
    st.error(f"Chart error: {exc}")

st.divider()

# ---------------------------------------------------------------------------
# Custom prediction panel
# ---------------------------------------------------------------------------
st.subheader("🔍 Predict Regime from Custom Returns")
st.caption("Paste comma-separated daily log returns (at least 63 values)")

raw_input  = st.text_area("Log returns", placeholder="0.001, -0.003, 0.005, …", height=100)
pred_asset = st.selectbox("Asset for prediction", ["nifty", "banknifty"])

if st.button("Classify Regime", type="primary"):
    try:
        log_returns = [
            float(x.strip())
            for x in raw_input.replace("\n", ",").split(",")
            if x.strip()
        ]
        if len(log_returns) < 63:
            st.error("Need at least 63 values.")
        else:
            res = requests.post(
                f"{API}/regime/predict",
                json={"asset": pred_asset, "log_returns": log_returns},
                timeout=30,
            ).json()

            r = res["regime"]
            msg = f"**{REGIME_LABELS[r]}** — Recommended position: {res['recommended_position']}x"
            if r == 2:
                st.error(msg)
            elif r == 1:
                st.warning(msg)
            else:
                st.success(msg)

            # SHAP bar chart
            st.markdown("**Why this regime?**")
            shap_items = sorted(
                res["shap_values"].items(), key=lambda x: abs(x[1]), reverse=True
            )
            features = [k.replace("_", " ").title() for k, _ in shap_items]
            values   = [v for _, v in shap_items]
            colors   = ["#e74c3c" if v > 0 else "#2ecc71" for v in values]

            fig2, ax2 = plt.subplots(figsize=(7, 2.5))
            ax2.barh(features[::-1], values[::-1], color=colors[::-1])
            ax2.axvline(0, color="gray", lw=0.8, ls="--")
            ax2.set_xlabel("SHAP Value (impact on P(High regime))")
            ax2.set_title("Feature Drivers")
            plt.tight_layout()
            st.pyplot(fig2)
            plt.close(fig2)

            col1, col2 = st.columns(2)
            col1.metric("Realized Vol 21d", f"{res['features']['realized_vol_21'] * 100:.1f}%")
            col2.metric("Vol Ratio",        f"{res['features']['vol_ratio']:.2f}")

    except Exception as exc:
        st.error(f"Error: {exc}")