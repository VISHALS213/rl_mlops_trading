"""
baseline.py — Baseline portfolio strategies for comparison with RL policy.

Strategies:
  1. Equal-Weight (EW)     : 1/N weight allocation, no rebalancing
  2. Buy-and-Hold (BnH)    : 1/N on day 1, hold forever

Run:
    python baseline.py
"""
import warnings; warnings.filterwarnings("ignore")
import os, json, logging
import numpy as np
import pandas as pd
from datetime import datetime

import config
from data_pipeline import run_pipeline

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def load_data():
    csv_path = os.path.join(config.DATA_DIR, "rl_dataset.csv")
    if os.path.exists(csv_path):
        df = pd.read_csv(csv_path)
        df["Date"] = pd.to_datetime(df["Date"])
    else:
        df = run_pipeline(period="500d")
        os.makedirs(config.DATA_DIR, exist_ok=True)
        df.to_csv(csv_path, index=False)
    df = df.drop_duplicates(subset=["Date", "Symbol"], keep="first")
    dc = df.groupby("Date")["Symbol"].nunique()
    df = df[df["Date"].isin(dc[dc == config.N_ASSETS].index)].reset_index(drop=True)
    df = df.sort_values(["Date", "Symbol"]).reset_index(drop=True)
    return df


def run_equal_weight(df_val):
    """Equal-weight: rebalance daily to 1/N."""
    dates   = sorted(df_val["Date"].unique())
    bal     = config.INITIAL_CAPITAL
    peak    = bal
    bal_hist = [bal]
    n       = config.N_ASSETS
    w       = np.full(n, 1.0 / n)

    for i in range(len(dates) - 1):
        day0 = df_val[df_val["Date"] == dates[i]].sort_values("Symbol")
        day1 = df_val[df_val["Date"] == dates[i + 1]].sort_values("Symbol")
        c0   = day0["Close"].values
        c1   = day1["Close"].values
        ret  = np.where(c0 > 0, (c1 - c0) / c0, 0.0)
        ret  = np.clip(ret, -0.15, 0.15)
        port_r = float(np.dot(w, ret))
        cost   = float(np.sum(np.abs(w - np.full(n, 1.0 / n)))) * config.TRANSACTION_COST
        bal   *= (1.0 + port_r - cost)
        peak   = max(peak, bal)
        bal_hist.append(bal)

    return _stats(np.array(bal_hist), "EqualWeight", dates)


def run_buy_and_hold(df_val):
    """Buy-and-hold: fix day-1 weights, never rebalance."""
    dates     = sorted(df_val["Date"].unique())
    n         = config.N_ASSETS
    w         = np.full(n, 1.0 / n)
    bal       = config.INITIAL_CAPITAL
    peak      = bal
    bal_hist  = [bal]

    for i in range(len(dates) - 1):
        day0 = df_val[df_val["Date"] == dates[i]].sort_values("Symbol")
        day1 = df_val[df_val["Date"] == dates[i + 1]].sort_values("Symbol")
        c0   = day0["Close"].values
        c1   = day1["Close"].values
        ret  = np.where(c0 > 0, (c1 - c0) / c0, 0.0)
        ret  = np.clip(ret, -0.15, 0.15)
        # update weights by price movement (no rebalancing)
        w_new = w * (1.0 + ret)
        w_new = w_new / (w_new.sum() + 1e-9)
        port_r = float(np.dot(w, ret))
        bal   *= (1.0 + port_r)
        peak   = max(peak, bal)
        w      = w_new
        bal_hist.append(bal)

    return _stats(np.array(bal_hist), "BuyAndHold", dates)


def _stats(bal_hist, name, dates):
    b   = bal_hist
    r   = np.diff(b) / (b[:-1] + 1e-9)
    n   = max(len(r), 1)
    tr  = b[-1] / b[0] - 1
    ar  = (1 + tr) ** (252 / n) - 1
    vol = r.std() * np.sqrt(252)
    sh  = ar / (vol + 1e-9)
    rm  = np.maximum.accumulate(b)
    mdd = ((rm - b) / (rm + 1e-9)).max()
    return {
        "strategy"        : name,
        "final_balance"   : round(float(b[-1]), 2),
        "total_return_pct": round(tr * 100, 3),
        "ann_return_pct"  : round(ar * 100, 3),
        "ann_vol_pct"     : round(vol * 100, 3),
        "sharpe"          : round(float(sh), 4),
        "max_drawdown_pct": round(mdd * 100, 3),
        "win_rate_pct"    : round(float((r > 0).mean() * 100), 2),
        "bal_hist"        : bal_hist.tolist(),
        "dates"           : [str(d)[:10] for d in dates],
    }


def main():
    logger.info("Loading validation data …")
    df       = load_data()
    dates_all = sorted(df["Date"].unique())
    split    = int(len(dates_all) * 0.75)
    val_d    = dates_all[split:]
    df_val   = df[df["Date"].isin(val_d)].reset_index(drop=True)

    logger.info("Running Equal-Weight baseline …")
    ew  = run_equal_weight(df_val)
    logger.info("Running Buy-and-Hold baseline …")
    bnh = run_buy_and_hold(df_val)

    print("\n" + "=" * 60)
    print("BASELINE RESULTS")
    print("=" * 60)
    for s in [ew, bnh]:
        print(f"\n{s['strategy']}")
        print(f"  Total Return : {s['total_return_pct']:+.2f}%")
        print(f"  Sharpe Ratio : {s['sharpe']:.3f}")
        print(f"  Max Drawdown : {s['max_drawdown_pct']:.2f}%")
        print(f"  Win Rate     : {s['win_rate_pct']:.1f}%")

    os.makedirs(config.LOG_DIR, exist_ok=True)
    out_path = os.path.join(config.LOG_DIR, "baseline_results.json")
    with open(out_path, "w") as f:
        json.dump({"equal_weight": ew, "buy_and_hold": bnh}, f, indent=2)
    logger.info(f"Baseline results saved → {out_path}")
    return ew, bnh


if __name__ == "__main__":
    main()
