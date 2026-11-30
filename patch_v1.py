import sys

PAIRS = [
    ('> This version is **SUPERSEDED** by',
     '> **ARCHIVED, not maintained.** This version is **SUPERSEDED** by'),
    ('For the end-to-end production platform featuring Next.js 14, forward-looking XGBoost prediction, GARCH, HMM, vectorbt backtesting, and MLflow experiment tracking, visit the [VIP repository](https://github.com/RaajitSingh1306/volatility-intelligence-platform). This repository is preserved for research lineage, multi-asset prototype reference, and historical evaluation.',
     "The successor was rebuilt around causal walk-forward variance forecasting (see the [VIP repository](https://github.com/RaajitSingh1306/volatility-intelligence-platform)). This repository is kept as a prototype record only. Its regimes come from an HMM fitted once on the full sample (look-ahead), its backtest numbers come from precomputed CSVs that this repo cannot regenerate, and the 1-day execution lag described below is not implemented anywhere in this repo's code, so none of the results below should be read as out-of-sample evidence."),
    ('Production platform adding forward-looking XGBoost predictive layer, walk-forward CV (AUC 0.7453), MLflow experiment tracking, Docker containerization, and Next.js 14 web interface. *(Active)*',
     'Causal walk-forward HAR-RV/GARCH/EWMA variance forecasting with a volatility-targeting overlay, Next.js 14 dashboard. It replaced an XGBoost regime classifier whose AUC headline (0.7453) was withdrawn after it varied 0.557 to 0.711 across seeds. *(Active)*'),
    ('### Backtest Performance Summary (April 2015',
     '### Backtest Performance Summary, precomputed in-sample, not reproducible from this repo (April 2015'),
    ('and `0.0x Cash` in High Vol with 1-day execution lag.',
     "and `0.0x Cash` in High Vol (the 1-day lag is not implemented in this repo's code)."),
    ('(1.0x / 0.5x / 0.0x) with a 1-day execution lag.',
     "(1.0x / 0.5x / 0.0x); the 1-day lag is not implemented in this repo's code."),
    ('v3 production flagship featuring forward XGBoost prediction, MLflow tracking, and Next.js 14.',
     'v3 successor: causal variance forecasting, volatility-targeting overlay, and Next.js 14.'),
    ('- **Unquantified Backward-Looking Bias**: HMM classifications represent contemporary state discovery rather than formal forward-looking out-of-sample prediction.',
     "- **Look-ahead in the labels**: `main.ipynb` fits the HMM once on the full sample and labels every day with `hmm.predict`, so each day's regime uses information from later days. The backtest is in-sample.\n- **Unverified lag claim**: the repo has no backtest code, so the 1-day execution lag cannot be checked here."),
    ('- **v3 (VIP)**: Forward-looking XGBoost layer, 5-fold walk-forward CV (AUC 0.7453), Next.js 14 dashboard, MLflow registry, Docker.',
     '- **v3 (VIP)**: Rebuilt as causal walk-forward variance forecasting (HAR-RV, GARCH, EWMA) plus a volatility-targeting overlay, Next.js 14 dashboard, Docker. The XGBoost layer was removed.'),
]


def read(path):
    with open(path, "r", encoding="utf-8", newline="") as f:
        return f.read()


def main():
    name = "Readme.md"
    try:
        text = read(name)
    except OSError:
        print("FILE MISSING:", name)
        sys.exit(1)
    eol = "\r\n" if "\r\n" in text else "\n"
    cur = text
    status = []
    for i, (old, new) in enumerate(PAIRS, 1):
        o = old.replace("\n", eol)
        n = new.replace("\n", eol)
        if n in cur:
            status.append((i, "ALREADY"))
            continue
        c = cur.count(o)
        if c == 0:
            status.append((i, "MISSING"))
        elif c > 1:
            status.append((i, "NOT-UNIQUE"))
        else:
            cur = cur.replace(o, n, 1)
            status.append((i, "PATCHED"))
    for i, s in status:
        print("pair %d  %s" % (i, s))
    if any(s in ("MISSING", "NOT-UNIQUE") for _, s in status):
        print("NOTHING WRITTEN")
        sys.exit(1)
    if cur != text:
        with open(name, "w", encoding="utf-8", newline="") as f:
            f.write(cur)
        print("wrote", name)


main()
