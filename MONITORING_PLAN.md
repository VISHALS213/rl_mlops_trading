# Monitoring Plan — RL Portfolio MLOps System

**Status:** Design Only (no live deployment)  
**Author:** Vishal S  
**Date:** 16 May 2026  

---

## Overview

This document describes what we would monitor if the RL Portfolio system were deployed in a real-world production trading environment. The monitoring strategy follows the MLOps principle of **"monitor everything that can go wrong in production"** and is organised across three layers: data, model, and business metrics.

---

## 1. Data Monitoring

### 1.1 Feature Drift (JS-Divergence)
We would continuously compare the distribution of live market features (RSI, MACD, ATR, etc.) against the training-time baseline histograms using Jensen-Shannon divergence.

- **Metric:** `data_drift_score` (mean JS-divergence across all features)
- **Alert threshold:** JS > 0.15 → WARNING; JS > 0.25 → CRITICAL (halt trading)
- **Tool:** `mlops_monitor.py::DriftDetector`, exposed via Prometheus gauge `data_drift_score`
- **Rationale:** If market microstructure shifts significantly (e.g., a new circuit-breaker rule, index recomposition, or volatility regime change), the agent's learned policy may no longer be valid. Drift detection is our early warning system.

### 1.2 Data Quality Checks
- **Missing prices:** Alert if any symbol has >2 consecutive NaN close prices
- **Stale data:** Alert if last price timestamp is >15 minutes old during market hours
- **Price anomalies:** Alert if any price moves >20% in a single 5-minute cycle (likely data error)

---

## 2. Model Performance Monitoring

### 2.1 Portfolio Value
- **Metric:** `portfolio_value` (₹)
- **Alert:** Portfolio < 70% of initial capital (₹70,000 from ₹1,00,000) → CRITICAL, halt trading

### 2.2 Drawdown
- **Metric:** `current_drawdown_pct`
- **Thresholds:**
  - > 10% → WARNING (review positions)
  - > 25% → CRITICAL (emergency stop, notify administrator)

### 2.3 Sharpe Ratio (Rolling 30-day)
- **Metric:** `live_sharpe`
- **Alert:** Rolling Sharpe < 0 for 5 consecutive cycles → model may have degraded; trigger retraining check

### 2.4 Daily P&L
- **Metric:** `daily_pnl_pct`
- **Alert:** Daily loss > 3% → CRITICAL, halt trading for the day

---

## 3. Trading Operations Monitoring

### 3.1 Position Concentration
- **Metric:** Max single-stock weight (`weight_<symbol>`)
- **Alert:** Any single position > 40% → WARNING (violates risk policy)
- **Tool:** `AlertManager::check_all` with `MAX_POSITION_PCT = 0.40`

### 3.2 Trade Execution Quality
- **Metric:** `trades_total` counter (by symbol and side)
- **Metric:** `trade_errors_total` counter
- **Alert:** Error rate > 5% of trades → WARNING; > 20% → CRITICAL (likely broker connectivity issue)

### 3.3 Trading Cycle Latency
- **Metric:** `cycle_duration_seconds` histogram
- **Alert:** P95 latency > 30s → WARNING (data pipeline is slow; may miss market window)

---

## 4. Retraining Triggers

| Trigger | Condition | Action |
|---|---|---|
| Data drift | Mean JS-divergence > 0.25 | Retrain on latest 500 days of data |
| Performance degradation | Rolling Sharpe < 0 for 5 days | Review + retrain |
| Capital erosion | Portfolio < 85% of start | Retrain with updated hyperparams |
| Scheduled | Monthly (first trading day) | Retrain as routine maintenance |

Retraining would be executed via `python train.py --tune` on the latest fetched dataset and the new model would be promoted via MLflow Model Registry after validation.

---

## 5. Observability Stack

| Component | Tool | Purpose |
|---|---|---|
| Metrics collection | Prometheus `:8000` | Scrape all gauges + counters every 15s |
| Visualisation | Grafana | Portfolio dashboard, drift heatmap, alert history |
| Live trading UI | Dash `:8050` | Real-time candlestick, equity curve, weight bars |
| Experiment tracking | MLflow `:5000` | Run history, parameter comparisons, artefact storage |
| Alert delivery | Log file + (optionally) email/Slack webhook | Immediate notification on critical events |

---

## 6. Monitoring Metrics Summary

```
We would track:
  ✓ Portfolio value and cumulative return (business health)
  ✓ Maximum drawdown and daily P&L (risk compliance)
  ✓ Rolling Sharpe ratio (model quality, live)
  ✓ Data drift score per feature (distribution shift early warning)
  ✓ Position concentration per stock (risk policy enforcement)
  ✓ Trade error rate and execution latency (operational reliability)
  ✓ Model version tag (which policy is live)
  ✓ Retraining history (when and why retrained)
```

---

*This is a design document. No live deployment exists; all trading is paper-only via yfinance.*
