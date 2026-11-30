# Volatility Regime Classifier — Nifty 50 & Bank Nifty (v1 Prototype)

Superseded by <https://github.com/RaajitSingh1306/volatility-intelligence-platform>
> [!WARNING]
> **SUPERSEDED ARCHITECTURE (v1 Prototype)**
> **ARCHIVED, not maintained.** This version is **SUPERSEDED** by the production-grade **[Volatility Intelligence Platform](https://github.com/RaajitSingh1306/volatility-intelligence-platform)** (v3 flagship).
> The successor was rebuilt around causal walk-forward variance forecasting (see the [VIP repository](https://github.com/RaajitSingh1306/volatility-intelligence-platform)). This repository is kept as a prototype record only. Its regimes come from an HMM fitted once on the full sample (look-ahead), its backtest numbers come from precomputed CSVs that this repo cannot regenerate, and the 1-day execution lag described below is not implemented anywhere in this repo's code, so none of the results below should be read as out-of-sample evidence.

[![Status: Superseded](https://img.shields.io/badge/Status-SUPERSEDED%20(v1%20Prototype)-critical)](#evolution-lineage)
[![Dual Asset](https://img.shields.io/badge/Assets-Nifty%2050%20%7C%20Bank%20Nifty-blue)](#5-data)
[![Regime Discovery](https://img.shields.io/badge/Model-Gaussian%20HMM%20(3--State)-purple)](#6-step-by-step-pipeline)
[![Explainability](https://img.shields.io/badge/XAI-Kernel%20SHAP-orange)](#6-step-by-step-pipeline)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](#16-license--disclaimer)

An end-to-end multi-asset volatility regime classification prototype covering **Nifty 50 (`^NSEI`)** and **Bank Nifty (`^NSEBANK`)**. The prototype engineers three volatility features, trains an unsupervised 3-state Gaussian Hidden Markov Model (HMM) with GARCH(1,1) conditional variance, explains regime probabilities with Kernel SHAP, runs an empirical regime position-sizing backtest, and exposes classifications via a **FastAPI backend** and **Streamlit dashboard**.

---

## Evolution Lineage

1. **v1 — Volatility Regime Classifier (This Repository)**: [GitHub: Volatility-Regime-Classifier](https://github.com/RaajitSingh1306/Volatility-Regime-Classifier) — Initial dual-asset prototype (`^NSEI` and `^NSEBANK`) with 3 features, Gaussian HMM, and Kernel SHAP. *(Superseded)*
2. **v2 — Volatility Classifier Simplified**: [GitHub: volatility-classifier-simplified](https://github.com/RaajitSingh1306/volatility-classifier-simplified) — Single-asset pipeline refactor with 15 engineered features, vectorbt backtesting, and surrogate TreeSHAP. *(Superseded)*
3. **v3 — Volatility Intelligence Platform (Final Production Flagship)**: [GitHub: volatility-intelligence-platform](https://github.com/RaajitSingh1306/volatility-intelligence-platform) — Causal walk-forward HAR-RV/GARCH/EWMA variance forecasting with a volatility-targeting overlay, Next.js 14 dashboard. It replaced an XGBoost regime classifier whose AUC headline (0.7453) was withdrawn after it varied 0.557 to 0.711 across seeds. *(Active)*

---

## Table of Contents

- [1. What This Project Does](#1-what-this-project-does)
- [2. Why It Was Built](#2-why-it-was-built)
- [3. System Architecture](#3-system-architecture)
- [4. Tech Stack & Libraries](#4-tech-stack--libraries)
- [5. Data](#5-data)
- [6. Step-by-Step Pipeline](#6-step-by-step-pipeline)
- [7. Problems Faced & How We Solved Them](#7-problems-faced--how-we-solved-them)
- [8. Results & Evaluation](#8-results--evaluation)
- [9. Project Structure](#9-project-structure)
- [10. Getting Started](#10-getting-started)
- [11. API Reference](#11-api-reference)
- [12. Deployment](#12-deployment)
- [13. Connected Portfolio Projects](#13-connected-portfolio-projects)
- [14. Limitations & Known Issues](#14-limitations--known-issues)
- [15. Roadmap / Evolution Path](#15-roadmap--evolution-path)
- [16. License & Disclaimer](#16-license--disclaimer)

---

## 1. What This Project Does

For both supported Indian equity indices (Nifty 50 and Bank Nifty), the system:

- **Ingests Multi-Asset Features**: Loads precomputed daily volatility feature matrices for Nifty 50 and Bank Nifty.
- **Discovers Unsupervised Regimes**: Fits a 3-state Gaussian HMM to cluster historical trading sessions into Low, Medium, and High volatility regimes.
- **Ensures Monotonic Regime Labels**: Enforces post-fit state remapping by sorting raw state means ascending by 21-day realized volatility (`0 = Low`, `1 = Medium`, `2 = High`).
- **Explains High-Vol Probabilities**: Computes Kernel SHAP attribution values explaining which feature pushed the market toward the High-risk regime.
- **Simulates Dynamic Position Sizing**: Evaluates an empirical allocation strategy: `1.0x Long` in Low Vol, `0.5x Long` in Medium Vol, and `0.0x Cash` in High Vol (the 1-day lag is not implemented in this repo's code).
- **Delivers Dual Interfaces**: Exposes inference endpoints via FastAPI and an interactive dashboard via Streamlit.

---

## 2. Why It Was Built

- **Overcoming Return Unpredictability**: As proven empirically in [Nifty-Time-Series](https://github.com/RaajitSingh1306/Nifty-Time-Series), raw daily index returns cannot be forecasted by linear models ($R^2 < 0.005$). However, second-moment return variance clusters persistently.
- **Dynamic Risk Sizing**: Rather than staying 100% invested through market crashes (such as March 2020), regime-based volatility models systematically de-risk equity exposure during turbulent phases.
- **Explainable Regime Attribution**: Regulators and institutional risk managers require transparency on why a model signals a transition into a cash regime. Kernel SHAP provides local feature attribution for risk management.

---

## 3. System Architecture

```text
┌────────────────────────────────────────────────────────────────────────┐
│                        PRECOMPUTED FEATURE DATA                        │
│                                                                        │
│   data/nifty_features.csv            data/banknifty_features.csv       │
│   (realized_vol_21, garch_vol, vol_ratio)                              │
└───────────────────────────────────┬────────────────────────────────────┘
                                    │
                                    ▼
┌────────────────────────────────────────────────────────────────────────┐
│                        MODEL TRAINING (main.ipynb)                     │
│                                                                        │
│   StandardScaler ──► GaussianHMM(n_components=3, random_state=42)     │
│         │                                                              │
│         ▼                                                              │
│   Ascending State Remapping: 0=Low, 1=Medium, 2=High                   │
│         │                                                              │
│         ├───────────────────────────────┐                              │
│         ▼                               ▼                              │
│   Kernel SHAP Attribution          Regime Backtest Evaluation          │
│   (models/shap_background_*.npy)   (data/*_backtest.csv)               │
└─────────────────────────────────────────┼──────────────────────────────┘
                                          │
                                          ▼
┌────────────────────────────────────────────────────────────────────────┐
│                         SERVING & USER INTERFACE                       │
│                                                                        │
│   FastAPI Backend (app.py)          Streamlit Frontend                 │
│   Port :8000                        (streamlit_app.py - Port :8501)    │
│   - GET /regime/current             - Regime timeline visualizer       │
│   - GET /regime/history             - Realized vs GARCH vol charts     │
│   - POST /regime/predict            - Custom prediction SHAP bar chart │
└────────────────────────────────────────────────────────────────────────┘
```

---

## 4. Tech Stack & Libraries

| Library / Tool | Version | Purpose | Rationale |
| --- | --- | --- | --- |
| **Python** | `>=3.10` | Core programming runtime | High-performance quantitative and ML execution |
| **hmmlearn** | `^0.3.0` | Unsupervised regime discovery | Efficient Baum-Welch EM implementation of Gaussian Hidden Markov Models |
| **arch** | `^6.2.0` | Econometric volatility modeling | Industry-standard conditional heteroskedasticity GARCH(1,1) estimation |
| **scikit-learn** | `^1.3.0` | Feature scaling & preprocessing | `StandardScaler` ensuring balanced feature distributions for Gaussian HMM |
| **SHAP** | `^0.44.0` | Model explainability | `KernelExplainer` for model-agnostic local Shapley value attribution |
| **FastAPI** | `^0.109.0` | Asynchronous REST backend | Modern, fast API framework with automatic OpenAPI Swagger documentation |
| **Streamlit** | `^1.31.0` | Interactive portfolio dashboard | Rapid web dashboard for risk visualization and user parameter testing |
| **pandas** | `^2.1.0` | Tabular data manipulation | Time series indexing and backtest equity calculations |
| **numpy** | `^1.26.0` | Vectorized numerical operations | Logarithmic return transforms and array serialization |
| **yfinance** | `^0.2.36` | Market data ingestion | Access to Nifty 50 and Bank Nifty historical price bars |

---

## 5. Data

- **Supported Assets**:
  - `nifty`: Nifty 50 Index (`^NSEI`).
  - `banknifty`: Bank Nifty Index (`^NSEBANK`).
- **Feature Set**:
  - `realized_vol_21`: 21-day rolling standard deviation of daily log returns, annualized with $\sqrt{252}$.
  - `garch_vol`: Annualized conditional volatility fitted via $GARCH(1,1)$.
  - `vol_ratio`: Short-term (5-day) realized volatility divided by medium-term (21-day) realized volatility.
- **Data Persistence**:
  - `data/nifty_features.csv` & `data/banknifty_features.csv`: Feature vectors plus mapped regime labels.
  - `data/nifty_backtest.csv` & `data/banknifty_backtest.csv`: Historical regime dates and cumulative equity trajectories.

---

## 6. Step-by-Step Pipeline

1. **Feature Ingestion & Standardization**: Load feature CSVs; apply `StandardScaler` to ensure mean 0 and variance 1 across features.
2. **Gaussian HMM Training**: Fit `GaussianHMM(n_components=3, covariance_type="full", n_iter=1000, random_state=42)` using Baum-Welch Expectation-Maximization.
3. **State Sorting & Relabeling**: Calculate mean 21-day realized volatility for each raw hidden state and remap labels monotonically:
   - State with lowest mean $\sigma \rightarrow \textbf{0 (Low Vol)}$
   - State with intermediate mean $\sigma \rightarrow \textbf{1 (Medium Vol)}$
   - State with highest mean $\sigma \rightarrow \textbf{2 (High Vol)}$
4. **Kernel SHAP Setup**: Initialize `shap.KernelExplainer` using a 100-sample background distribution; save background vectors to `.npy` files.
5. **Backtest Simulation**: Evaluate regime-based position sizing (1.0x / 0.5x / 0.0x); the 1-day lag is not implemented in this repo's code.
6. **Artifact Persistence**: Save models (`models/hmm_*.pkl`), scalers (`models/scaler_*.pkl`), and background arrays (`models/shap_background_*.npy`).
7. **REST & Dashboard Serving**: Expose endpoints via FastAPI (`app.py`) and launch visual dashboard via Streamlit (`streamlit_app.py`).

---

## 7. Problems Faced & How We Solved Them

| Problem | Impact | How We Got Around It |
| --- | --- | --- |
| **HMM state labels are randomly permuted** every training run | State 0 could mean "High Vol" in one run and "Low Vol" in the next, making production API regime labels unpredictable | Implemented **post-fit state remapping**: computed mean `realized_vol_21` per raw state and sorted ascending, guaranteeing State 0 = Low, 1 = Medium, 2 = High consistently |
| **Kernel SHAP was computationally expensive** | `shap.KernelExplainer` took multiple seconds per prediction, causing REST API latency spikes | Limited background samples to 100 rows and explained observations to 200 rows. Pre-saved SHAP background arrays (`.npy`) at training time to avoid recomputation at API startup |
| **GARCH fitting failures** on custom return inputs | GARCH(1,1) occasionally failed to converge on custom log returns, crashing the `/regime/predict` endpoint | Added a **fallback mechanism**: if numerical MLE fitting fails, the API calculates volatility using a weighted combination of 21-day and 5-day realized volatility instead |
| **Feature CSVs must be precomputed** before training | The notebook assumed feature CSVs already existed — no automated end-to-end data download script | Documented the dependency explicitly and committed precomputed CSVs in `data/`. This limitation directly motivated the automated v2 refactor with yfinance integration |
| **Backtest results precomputed, not reproducible** | No standalone backtest script existed — results were static CSVs with no way to modify transaction costs or rebalance rules | Consumed precomputed CSVs as-is for the API/dashboard. Acknowledged this limitation and resolved it in v2 with modular `vectorbt` backtesting |

---

## 8. Results & Evaluation

### Backtest Performance Summary, precomputed in-sample, not reproducible from this repo (April 2015 – April 2026, 2,708+ Sessions)

| Metric | Nifty 50 Strategy | Nifty 50 Buy & Hold | Bank Nifty Strategy | Bank Nifty Buy & Hold |
| --- | :---: | :---: | :---: | :---: |
| **Total Return** | **+79.60%** | +129.28% | **+80.70%** | +120.26% |
| **CAGR** | **5.47%** | 7.84% | **5.53%** | 7.44% |
| **Annualized Volatility** | **8.45%** | 16.41% | **12.84%** | 21.82% |
| **Maximum Drawdown** | **-15.50%** | -40.04% | **-22.13%** | -50.35% |
| **Sharpe Ratio ($R_f = 0$)** | **0.687** | 0.554 | **0.492** | 0.447 |
| **Sharpe Ratio ($R_f = 6.5\%$)** | -0.122 | +0.081 | -0.076 | +0.043 |

### Core Quantitative Insights

- **Volatility Halved**: The strategy cut portfolio volatility almost in half (8.45% vs 16.41% on Nifty 50; 12.84% vs 21.82% on Bank Nifty).
- **Drawdown Protection**: Maximum capital impairment was curtailed from -40.04% to -15.50% on Nifty by holding cash during the 2020 COVID crash.
- **Risk-Return Tradeoff**: De-risking in Medium and High regimes sacrifices unhedged upside compounding, but achieves superior risk-adjusted returns when evaluated against zero-benchmark volatility.

---

## 9. Project Structure

```text
Volatility Classifier/
├── main.ipynb              # HMM training, state remapping, and Kernel SHAP notebook
├── app.py                  # FastAPI backend serving predictions and SHAP vectors
├── streamlit_app.py        # Streamlit interactive dashboard
├── requirements.txt        # Python dependencies
├── Readme.md               # Project documentation
├── data/
│   ├── nifty_raw.csv       # Raw Nifty 50 price data
│   ├── banknifty_raw.csv   # Raw Bank Nifty price data
│   ├── nifty_features.csv  # 3 features + HMM regime labels
│   ├── banknifty_features.csv
│   ├── nifty_backtest.csv  # Precomputed backtest equity curves
│   └── banknifty_backtest.csv
└── models/
    ├── hmm_*.pkl           # Serialized Gaussian HMM models
    ├── scaler_*.pkl        # Fitted StandardScaler objects
    └── shap_background_*.npy # Precomputed SHAP background arrays
```

---

## 10. Getting Started

### 1. Environment Setup

```bash
git clone https://github.com/RaajitSingh1306/Volatility-Regime-Classifier.git
cd "Volatility Classifier"

# Create virtual environment
python -m venv venv

# Activate virtual environment
# Windows (PowerShell):
.\venv\Scripts\Activate.ps1
# Linux / macOS:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Train Models & Generate Artifacts

```bash
jupyter notebook main.ipynb
```

Run all cells to fit the HMMs, generate remapped states, and serialize model artifacts to `models/`.

### 3. Launch FastAPI Backend

In **Terminal 1**:

```bash
uvicorn app:app --reload --port 8000
```

- API Base URL: `http://127.0.0.1:8000`
- Swagger Docs: `http://127.0.0.1:8000/docs`

### 4. Launch Streamlit Dashboard

In **Terminal 2**:

```bash
streamlit run streamlit_app.py
```

- Web Dashboard: `http://localhost:8501`

---

## 11. API Reference

### Endpoints

| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/` | Health check and version |
| `GET` | `/regime/current` | Latest regime and volatility metrics for both assets |
| `GET` | `/regime/history?asset=nifty&last_n=252` | Historical prices, regimes, volatilities, and equity curves |
| `POST` | `/regime/predict` | Classify custom log return sequence (min 63 points) with SHAP |

### Sample Custom Prediction Request (`POST /regime/predict`)

```bash
curl -X POST http://127.0.0.1:8000/regime/predict \
  -H "Content-Type: application/json" \
  -d '{"asset":"nifty","log_returns":[0.001,-0.003,0.005, ... (min 63 values)]}'
```

---

## 12. Deployment

As a research prototype, deployment was performed locally via Uvicorn and Streamlit. For production cloud containerization, refer to the v3 flagship [Volatility Intelligence Platform](https://github.com/RaajitSingh1306/volatility-intelligence-platform).

---

## 13. Connected Portfolio Projects

- **[Volatility Classifier Simplified](https://github.com/RaajitSingh1306/volatility-classifier-simplified)**: v2 single-asset refactor with 15 features, vectorbt backtesting, and surrogate TreeSHAP.
- **[Volatility Intelligence Platform](https://github.com/RaajitSingh1306/volatility-intelligence-platform)**: v3 successor: causal variance forecasting, volatility-targeting overlay, and Next.js 14.
- **[Nifty Sector Rotation](https://github.com/RaajitSingh1306/Nifty-Sector-Rotation)**: Cross-sectional momentum strategy utilizing volatility filters.
- **[Nifty-Time-Series](https://github.com/RaajitSingh1306/Nifty-Time-Series)**: Econometric analysis demonstrating the random-walk nature of returns that motivated regime clustering.

---

## 14. Limitations & Known Issues

- **Superseded by v3 VIP**: This v1 prototype has been replaced by the production Volatility Intelligence Platform.
- **Precomputed Feature Reliance**: Does not include automated live data download in the training notebook.
- **Kernel SHAP Latency**: Model-agnostic Kernel SHAP takes seconds to evaluate on custom inputs compared to sub-25ms TreeSHAP.
- **Static Backtest CSVs**: Backtest figures were pre-generated rather than driven by a reproducible event-driven simulation library.
- **Look-ahead in the labels**: `main.ipynb` fits the HMM once on the full sample and labels every day with `hmm.predict`, so each day's regime uses information from later days. The backtest is in-sample.
- **Unverified lag claim**: the repo has no backtest code, so the 1-day execution lag cannot be checked here.

---

## 15. Roadmap / Evolution Path

This repository reached completion as a prototype and evolved directly into:

- **v2 (Simplified)**: Automated yfinance download, 15 features, vectorbt backtesting, modular code.
- **v3 (VIP)**: Rebuilt as causal walk-forward variance forecasting (HAR-RV, GARCH, EWMA) plus a volatility-targeting overlay, Next.js 14 dashboard, Docker. The XGBoost layer was removed.

---

## 16. License & Disclaimer

### License

This project is licensed under the [MIT License](https://opensource.org/licenses/MIT).

### Disclaimer

This software is intended strictly for quantitative finance research and academic prototype demonstration. It does not constitute investment advice.
