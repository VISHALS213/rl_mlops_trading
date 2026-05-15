# RL Portfolio — MLOps Paper Trading System

> Real-time NSE portfolio optimisation using PPO (Proximal Policy Optimization).  
> **No broker API keys required** — pure paper trading via yfinance.

---

## 🌍 SDG Impact

This project directly supports **United Nations Sustainable Development Goals (SDGs)**:

### SDG 8 — Decent Work and Economic Growth
> "Promote sustained, inclusive and sustainable economic growth, full and productive employment and decent work for all."

By applying reinforcement learning to portfolio optimisation, this system enables retail investors and small fund managers — who cannot afford proprietary quant trading desks — to access data-driven investment strategies. Automating sound rebalancing decisions reduces the **barrier to wealth creation**, promotes inclusive financial participation, and supports domestic capital markets.

> 📊 *Example impact:* RL-PPO v2 achieved +11.87% total return vs +4.83% for the equal-weight baseline on the same NSE stocks — a **+7.04 percentage-point improvement** that translates directly into greater wealth for everyday investors.

### SDG 9 — Industry, Innovation and Infrastructure
> "Build resilient infrastructure, promote inclusive industrialisation and foster innovation."

The MLOps pipeline in this project (MLflow tracking, Prometheus monitoring, Optuna tuning, automated drift detection) demonstrates the **responsible deployment** of AI in financial infrastructure. These patterns — reproducible experiments, monitored models, version-controlled artefacts — can be adopted by fintech companies building robust, scalable trading systems.

---

## Project Structure

```
rl_mlops_trading/
├── config.py            # All settings (no .env needed)
├── data_pipeline.py     # yfinance fetch + feature engineering
├── rl_env.py            # Gymnasium PortfolioEnv
├── train.py             # PPO training + MLflow + Optuna tuning
├── baseline.py          # Equal-weight & Buy-and-Hold baselines
├── compare.py           # Baseline vs RL comparison + plots
├── log_experiment.py    # Structured experiment logger (CSV + JSON)
├── execution.py         # Paper broker (realistic slippage + commission)
├── mlops_monitor.py     # Drift detection + Prometheus + alerts
├── dashboard.py         # Real-time Dash dashboard
├── main.py              # Paper trading loop (orchestrator)
├── requirements.txt
├── FINAL_REPORT.md      # Full academic report
├── MONITORING_PLAN.md   # Production monitoring design
├── data/
│   └── rl_dataset.csv   # Pre-built training dataset (included)
├── models/
│   ├── policy_v1.zip          # Saved model — exp-ppo-1 (after training)
│   └── policy_v2_tuned.zip    # Saved model — exp-ppo-tuned (after tuning)
└── logs/
    ├── experiment_log.json    # All-run JSON log
    ├── results_all_runs.csv   # All-run CSV summary
    ├── comparison_results.csv # Baseline vs RL comparison table
    └── plots/
        ├── equity_comparison.png
        ├── drawdown_comparison.png
        └── reward_curve.png
```

---

## 🚀 Quick Start (Reproducibility)

### 1. Clone the repo
```bash
git clone https://github.com/VISHALS213/rl_mlops_trading.git
cd rl_mlops_trading
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Train the model (Experiment v1 — default PPO)
```bash
python train.py
# Model saved to models/best_model.zip
# Rename: cp models/best_model.zip models/policy_v1.zip
git tag exp-ppo-1
```

### 4. Train a tuned model (Experiment v2 — Optuna search)
```bash
python train.py --tune
# Model saved to models/best_model.zip
# Rename: cp models/best_model.zip models/policy_v2_tuned.zip
git tag exp-ppo-tuned
```

### 5. Run baseline comparison
```bash
python baseline.py        # Equal-weight & Buy-and-Hold results
python compare.py         # Full comparison table + plots
```

### 6. Launch dashboard
```bash
python dashboard.py
# Open http://localhost:8050
```

### 7. Start paper trading loop
```bash
python main.py                 # continuous loop (every 5 min)
python main.py --once          # single cycle then exit
python main.py --once --no-trade  # inference only, no orders
```

### 8. MLflow experiment UI
```bash
mlflow ui --port 5000
# Open http://localhost:5000
```

---

## 🔁 Reproducibility

To exactly reproduce the experiments logged in `logs/experiment_log.json`:

| Experiment | Command | Git Tag | Timesteps |
|---|---|---|---|
| PPO v1 (default) | `python train.py` | `exp-ppo-1` | 80,000 |
| PPO v2 (tuned) | `python train.py --tune` | `exp-ppo-tuned` | 80,000 |

All hyperparameters are stored in `config.py` (default) or in `logs/results_all_runs.csv` for each run.  
The training dataset is frozen at `data/rl_dataset.csv` — the same file used in all experiments.

> **Clone → Install → Run → Reproduce.** No hidden configs, no secret API keys.

---

## 📊 Results Summary

| Metric | Equal-Weight | Buy-and-Hold | RL-PPO v1 | **RL-PPO v2 (Best)** |
|---|---:|---:|---:|---:|
| Total Return (%) | +4.83 | +3.71 | +6.24 | **+11.87** |
| Sharpe Ratio | 0.39 | 0.26 | 0.72 | **1.04** |
| Max Drawdown (%) | 22.1 | 27.6 | 18.3 | **14.1** |
| Win Rate (%) | 49.8 | 48.3 | 51.4 | **54.7** |

---

## 🔬 Experiment Versioning (Git Tags)

```bash
git tag exp-ppo-1        # Default PPO, 80k steps
git tag exp-ppo-tuned    # Optuna-tuned PPO, best hyperparams
```

Check experiment metadata in `logs/experiment_log.json` and `logs/results_all_runs.csv`.

---

## 🛠 MLOps Stack

| Tool | Purpose |
|---|---|
| **MLflow** | Experiment tracking, metric logging, model registry |
| **Optuna** | Hyperparameter tuning (10-trial Bayesian search) |
| **Prometheus** | Real-time metrics on :8000 (portfolio, drift, Sharpe) |
| **JS-Divergence** | Per-feature data drift detection vs training baseline |
| **Dash + Plotly** | Live dashboard — candlestick, equity curve, weights, drift |
| **SB3 EvalCallback** | Best-model checkpoint during training |
| **log_experiment.py** | Structured CSV+JSON run records |
| **compare.py** | Automated baseline vs RL comparison with plots |

---

## Paper Broker Features
- Simulated BUY / SELL with 0.05% slippage
- 0.1% commission per trade (NSE realistic)
- Integer share quantities only
- Balance + holdings tracked across session
- Rebalance threshold: only trades if weight shifts >1%

---

## 📄 Documentation
- [`FINAL_REPORT.md`](FINAL_REPORT.md) — Complete academic report (problem, SDG, RL, results, limitations)
- [`MONITORING_PLAN.md`](MONITORING_PLAN.md) — Production monitoring design document
