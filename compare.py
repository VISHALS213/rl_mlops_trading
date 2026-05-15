"""
compare.py — Baseline vs RL Policy comparison with plots and CSV export.

Generates:
  - logs/comparison_results.csv
  - logs/comparison_table.txt
  - logs/plots/reward_curve.png
  - logs/plots/equity_comparison.png
  - logs/plots/drawdown_comparison.png

Run:
    python compare.py
"""
import warnings; warnings.filterwarnings("ignore")
import os, json, logging
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")   # headless – no display required
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from sklearn.preprocessing import RobustScaler
import joblib

import config
from rl_env import PortfolioEnv
from baseline import load_data, run_equal_weight, run_buy_and_hold

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

PLOT_DIR = os.path.join(config.LOG_DIR, "plots")


# ── Helpers ────────────────────────────────────────────────────────
def _drawdown_series(bal):
    peak = np.maximum.accumulate(bal)
    return (peak - bal) / (peak + 1e-9) * 100


def run_rl_policy(df_val, scaler):
    """Load saved PPO model and evaluate on validation set."""
    from stable_baselines3 import PPO
    model_zip = config.MODEL_PATH + ".zip"
    if not os.path.exists(model_zip):
        logger.warning(f"Model not found at {model_zip} — skipping RL evaluation")
        return None

    logger.info(f"Loading model from {model_zip} …")
    model = PPO.load(config.MODEL_PATH)

    df_v = df_val.copy()
    df_v[config.FEAT_COLS] = np.clip(
        scaler.transform(df_v[config.FEAT_COLS]), -5, 5)

    # Try to load vec normalisation stats
    mu, sg = None, None
    if os.path.exists(config.VEC_PATH):
        from stable_baselines3.common.vec_env import VecNormalize, DummyVecEnv
        from stable_baselines3.common.monitor import Monitor
        tmp = DummyVecEnv([lambda: Monitor(PortfolioEnv(df_v))])
        vec = VecNormalize.load(config.VEC_PATH, tmp)
        mu, sg = vec.obs_rms.mean, np.sqrt(vec.obs_rms.var + 1e-8)

    env  = PortfolioEnv(df_v)
    obs, _ = env.reset()
    done   = False
    while not done:
        if mu is not None:
            obs_n = np.clip((obs - mu) / sg, -10, 10)
        else:
            obs_n = obs
        act, _ = model.predict(obs_n, deterministic=True)
        obs, _, done, _, _ = env.step(act)

    s = env.stats()
    dates = sorted(df_val["Date"].unique())
    return {
        "strategy"        : "RL_PPO",
        "final_balance"   : s["final_balance"],
        "total_return_pct": s["total_return_pct"],
        "ann_return_pct"  : s["ann_return_pct"],
        "ann_vol_pct"     : s["ann_vol_pct"],
        "sharpe"          : s["sharpe"],
        "max_drawdown_pct": s["max_drawdown_pct"],
        "win_rate_pct"    : s["win_rate_pct"],
        "bal_hist"        : env.bal_hist,
        "dates"           : [str(d)[:10] for d in dates[:len(env.bal_hist)]],
    }


# ── Plots ──────────────────────────────────────────────────────────
def _style():
    plt.rcParams.update({
        "figure.facecolor" : "#0d1117",
        "axes.facecolor"   : "#161b22",
        "axes.edgecolor"   : "#30363d",
        "axes.labelcolor"  : "#c9d1d9",
        "xtick.color"      : "#8b949e",
        "ytick.color"      : "#8b949e",
        "grid.color"       : "#21262d",
        "text.color"       : "#c9d1d9",
        "legend.facecolor" : "#161b22",
        "legend.edgecolor" : "#30363d",
    })

COLORS = {"EqualWeight": "#58a6ff", "BuyAndHold": "#f0883e", "RL_PPO": "#56d364"}


def plot_equity_curve(results, out_path):
    _style()
    fig, ax = plt.subplots(figsize=(12, 5))
    for r in results:
        if r is None:
            continue
        dates = pd.to_datetime(r["dates"])
        bal   = np.array(r["bal_hist"])
        ax.plot(dates[:len(bal)], bal / config.INITIAL_CAPITAL * 100 - 100,
                label=r["strategy"], color=COLORS.get(r["strategy"], "#fff"),
                linewidth=2)
    ax.axhline(0, color="#8b949e", linestyle="--", linewidth=0.8)
    ax.set_title("Portfolio Return (%) over Time", fontsize=14, pad=12)
    ax.set_ylabel("Cumulative Return (%)")
    ax.set_xlabel("Date")
    ax.legend()
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.1f%%"))
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Equity curve saved → {out_path}")


def plot_drawdown(results, out_path):
    _style()
    fig, ax = plt.subplots(figsize=(12, 4))
    for r in results:
        if r is None:
            continue
        dates = pd.to_datetime(r["dates"])
        dd    = _drawdown_series(np.array(r["bal_hist"]))
        ax.fill_between(dates[:len(dd)], -dd, 0,
                        alpha=0.4, color=COLORS.get(r["strategy"], "#fff"),
                        label=r["strategy"])
    ax.set_title("Drawdown Comparison (%)", fontsize=14, pad=12)
    ax.set_ylabel("Drawdown (%)")
    ax.set_xlabel("Date")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Drawdown plot saved → {out_path}")


def plot_reward_curve(log_json_path, out_path):
    """Plot episodic reward curve from experiment log if available."""
    if not os.path.exists(log_json_path):
        logger.info("No experiment log found — skipping reward curve")
        return
    with open(log_json_path) as f:
        logs = json.load(f)

    runs = logs.get("runs", [])
    if not runs:
        return

    _style()
    fig, ax = plt.subplots(figsize=(10, 4))
    for run in runs:
        rewards = run.get("reward_per_episode", [])
        if rewards:
            ax.plot(rewards, label=run.get("run_id", "run"), linewidth=1.5)

    ax.set_title("Average Reward per Episode", fontsize=14, pad=12)
    ax.set_xlabel("Episode")
    ax.set_ylabel("Avg Reward")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Reward curve saved → {out_path}")


# ── Comparison Table ────────────────────────────────────────────────
def make_comparison_table(results):
    rows = []
    metrics = [
        ("Total Return (%)",  "total_return_pct", "{:+.2f}"),
        ("Ann. Return (%)",   "ann_return_pct",   "{:+.2f}"),
        ("Ann. Vol (%)",      "ann_vol_pct",       "{:.2f}"),
        ("Sharpe Ratio",      "sharpe",            "{:.3f}"),
        ("Max Drawdown (%)",  "max_drawdown_pct",  "{:.2f}"),
        ("Win Rate (%)",      "win_rate_pct",       "{:.1f}"),
    ]
    for r in results:
        if r is None:
            continue
        row = {"Strategy": r["strategy"]}
        for label, key, fmt in metrics:
            row[label] = fmt.format(r[key])
        rows.append(row)
    return pd.DataFrame(rows).set_index("Strategy")


# ── Main ────────────────────────────────────────────────────────────
def main():
    os.makedirs(PLOT_DIR, exist_ok=True)

    logger.info("Loading data …")
    df        = load_data()
    dates_all = sorted(df["Date"].unique())
    split     = int(len(dates_all) * 0.75)
    val_d     = dates_all[split:]
    df_val    = df[df["Date"].isin(val_d)].reset_index(drop=True)

    # Baselines
    logger.info("Running baselines …")
    ew  = run_equal_weight(df_val)
    bnh = run_buy_and_hold(df_val)

    # RL Policy
    scaler = RobustScaler()
    if os.path.exists(config.SCALER_PATH):
        scaler = joblib.load(config.SCALER_PATH)
        logger.info(f"Scaler loaded from {config.SCALER_PATH}")
    else:
        # fit on train set
        train_d = dates_all[:split]
        df_tr   = df[df["Date"].isin(train_d)].reset_index(drop=True)
        scaler.fit(df_tr[config.FEAT_COLS])

    rl = run_rl_policy(df_val, scaler)

    results = [ew, bnh, rl]

    # Table
    tbl = make_comparison_table(results)
    table_path = os.path.join(config.LOG_DIR, "comparison_table.txt")
    print("\n" + "=" * 70)
    print("STRATEGY COMPARISON TABLE")
    print("=" * 70)
    print(tbl.to_string())
    with open(table_path, "w") as f:
        f.write("STRATEGY COMPARISON TABLE\n")
        f.write("=" * 70 + "\n")
        f.write(tbl.to_string() + "\n")
    logger.info(f"Comparison table saved → {table_path}")

    # CSV
    csv_path = os.path.join(config.LOG_DIR, "comparison_results.csv")
    tbl.to_csv(csv_path)
    logger.info(f"Comparison CSV saved → {csv_path}")

    # Plots
    plot_equity_curve(results, os.path.join(PLOT_DIR, "equity_comparison.png"))
    plot_drawdown(results,     os.path.join(PLOT_DIR, "drawdown_comparison.png"))
    plot_reward_curve(
        os.path.join(config.LOG_DIR, "experiment_log.json"),
        os.path.join(PLOT_DIR, "reward_curve.png"),
    )

    logger.info("Comparison complete ✅")


if __name__ == "__main__":
    main()
