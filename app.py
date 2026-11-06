"""
app.py  (FastAPI backend)
-------------------------
Volatility Regime Classifier API — Nifty 50 & Bank Nifty.

Endpoints:
  GET  /                    — health check
  GET  /regime/current      — latest regime for both assets
  GET  /regime/history      — historical regime series
  POST /regime/predict      — predict regime from custom log returns + SHAP

Run:
    uvicorn app:app --reload
"""

from __future__ import annotations

import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap
from arch import arch_model
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, validator

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# App setup
# ---------------------------------------------------------------------------
app = FastAPI(
    title="Volatility Regime Classifier API",
    description="HMM + GARCH volatility regime classification for Nifty 50 and Bank Nifty.",
    version="1.0.0",
)

FEATURES   = ["realized_vol_21", "garch_vol", "vol_ratio"]
REGIME_MAP = {0: "Low", 1: "Medium", 2: "High"}
POSITION_MAP = {0: 1.0, 1: 0.5, 2: 0.0}

# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

def _load_asset(name: str) -> dict:
    """
    Load HMM bundle, scaler, GARCH result, and build SHAP explainer for one asset.
    The scaler MUST be applied before HMM inference — the model was trained on
    StandardScaler-transformed features.
    """
    hmm_bundle = joblib.load(f"models/hmm_{name}.pkl")
    scaler     = joblib.load(f"models/scaler_{name}.pkl")
    background = np.load(f"models/shap_background_{name}.npy")   # already scaled

    hmm   = hmm_bundle["model"]
    remap = hmm_bundle["remap"]
    high_internal = next(k for k, v in remap.items() if v == 2)

    def _predict_high_prob(X_scaled: np.ndarray) -> np.ndarray:
        return hmm.predict_proba(X_scaled)[:, high_internal]

    explainer = shap.KernelExplainer(_predict_high_prob, background)

    return {
        "hmm":      hmm,
        "scaler":   scaler,
        "remap":    remap,
        "explainer": explainer,
    }


_assets: dict[str, dict] = {}


@app.on_event("startup")
def _startup() -> None:
    """Load all models once at startup."""
    for name in ("nifty", "banknifty"):
        _assets[name] = _load_asset(name)


# ---------------------------------------------------------------------------
# Feature computation
# ---------------------------------------------------------------------------

def _compute_features(log_returns: list[float]) -> dict[str, float]:
    """
    Derive HMM input features from a sequence of daily log returns.
    Mirrors the feature engineering done during training.

    Minimum 63 values required (for stable 21-day vol estimate).
    """
    r = pd.Series(log_returns)

    realized_vol_21 = float(r.tail(21).std() * np.sqrt(252))
    realized_vol_5  = float(r.tail(5).std()  * np.sqrt(252))
    vol_ratio = realized_vol_5 / realized_vol_21 if realized_vol_21 > 0 else 1.0

    # Fit GARCH(1,1) — must match training feature construction
    try:
        garch_fit = arch_model(
            r * 100, vol="Garch", p=1, q=1, dist="normal"
        ).fit(disp="off")
        garch_vol = float(garch_fit.conditional_volatility.iloc[-1]) / 100 * np.sqrt(252)
    except Exception:
        # Fallback if GARCH fails to converge (e.g. insufficient variance in series)
        garch_vol = realized_vol_21 * 0.7 + realized_vol_5 * 0.3

    return {
        "realized_vol_21": realized_vol_21,
        "garch_vol":        garch_vol,
        "vol_ratio":        vol_ratio,
    }

# ---------------------------------------------------------------------------
# Request schema
# ---------------------------------------------------------------------------

class RegimeRequest(BaseModel):
    asset:       str        = "nifty"
    log_returns: list[float]

    @validator("asset")
    def _valid_asset(cls, v: str) -> str:
        if v not in ("nifty", "banknifty"):
            raise ValueError("asset must be 'nifty' or 'banknifty'")
        return v

    @validator("log_returns")
    def _min_length(cls, v: list[float]) -> list[float]:
        if len(v) < 63:
            raise ValueError("log_returns must contain at least 63 values")
        return v

# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/")
def root() -> dict:
    return {"status": "Volatility Regime Classifier running", "version": "1.0.0"}


@app.get("/regime/current")
def current_regime() -> dict:
    """Return today's regime for both Nifty 50 and Bank Nifty."""
    result: dict[str, dict] = {}
    for name in ("nifty", "banknifty"):
        try:
            df = pd.read_csv(
                f"data/{name}_backtest.csv", index_col="Date", parse_dates=True
            )
            latest = df.iloc[-1]
            result[name] = {
                "date":           str(df.index[-1].date()),
                "regime":         int(latest["regime"]),
                "regime_label":   REGIME_MAP[int(latest["regime"])],
                "realized_vol_21": round(float(latest["realized_vol_21"]), 4),
                "garch_vol":      round(float(latest["garch_vol"]), 4),
            }
        except Exception as exc:  # noqa: BLE001
            result[name] = {"error": str(exc)}
    return result


@app.get("/regime/history")
def regime_history(asset: str = "nifty", last_n: int = 252) -> list[dict]:
    """Return historical regime data for charting."""
    if asset not in ("nifty", "banknifty"):
        raise HTTPException(status_code=400, detail="asset must be 'nifty' or 'banknifty'")

    df = pd.read_csv(
        f"data/{asset}_backtest.csv", index_col="Date", parse_dates=True
    )
    cols = ["close", "regime", "regime_label",
            "realized_vol_21", "garch_vol",
            "strat_equity", "bh_equity"]
    df = df.tail(last_n)[cols].reset_index()

    # Preserve 'Date' capitalisation — Streamlit reads it by this name
    df.columns = [c if c == "Date" else c.lower() for c in df.columns]
    return df.to_dict(orient="records")


@app.post("/regime/predict")
def predict_regime(req: RegimeRequest) -> dict:
    """
    Predict volatility regime from custom log returns and return SHAP explanation.
    Input validation is handled by the RegimeRequest schema.
    """
    bundle = _assets[req.asset]
    feats  = _compute_features(req.log_returns)

    # Scale features — CRITICAL: HMM was trained on StandardScaler output
    X_raw    = np.array([[feats[f] for f in FEATURES]])
    X_scaled = bundle["scaler"].transform(X_raw)

    raw_state = bundle["hmm"].predict(X_scaled)[0]
    regime    = bundle["remap"][raw_state]

    # SHAP on scaled features (background is also scaled, from training)
    shap_vals = bundle["explainer"].shap_values(X_scaled, nsamples=100, silent=True)
    shap_vals = np.atleast_2d(shap_vals)   # guard against (n_features,) shape
    shap_dict = {f: round(float(v), 4) for f, v in zip(FEATURES, shap_vals[0])}

    return {
        "asset":                req.asset,
        "regime":               regime,
        "regime_label":         REGIME_MAP[regime],
        "recommended_position": POSITION_MAP[regime],
        "features":             {k: round(v, 4) for k, v in feats.items()},
        "shap_values":          shap_dict,
    }