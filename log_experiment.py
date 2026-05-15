"""
log_experiment.py — Experiment logger that writes structured run records.

Outputs:
  - logs/experiment_log.json   (append-mode, all runs)
  - logs/results_<run_id>.csv  (per-run CSV)

Usage (called automatically by train.py, or directly):
    python log_experiment.py
"""
import os, json, csv, uuid, logging
from datetime import datetime
import config

logger = logging.getLogger(__name__)


def generate_run_id(prefix="run"):
    """Return a deterministic-ish ID: prefix + date + short uuid."""
    ts   = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    uid  = str(uuid.uuid4())[:6]
    return f"{prefix}_{ts}_{uid}"


def log_run(
    run_id        : str,
    run_name      : str,
    timesteps     : int,
    avg_reward    : float,
    total_return_pct: float,
    sharpe        : float,
    max_drawdown_pct: float,
    win_rate_pct  : float,
    hyperparams   : dict,
    extra         : dict | None = None,
):
    """
    Persist a training-run record to:
      - logs/experiment_log.json  (line-delimited JSON, all runs)
      - logs/results_<run_id>.csv (single-run CSV)
    """
    os.makedirs(config.LOG_DIR, exist_ok=True)

    record = {
        "run_id"           : run_id,
        "run_name"         : run_name,
        "timestamp"        : datetime.utcnow().isoformat(),
        "timesteps"        : timesteps,
        "avg_reward"       : round(float(avg_reward),        4),
        "total_return_pct" : round(float(total_return_pct),  3),
        "sharpe"           : round(float(sharpe),            4),
        "max_drawdown_pct" : round(float(max_drawdown_pct),  3),
        "win_rate_pct"     : round(float(win_rate_pct),      2),
        "hyperparams"      : hyperparams,
        **(extra or {}),
    }

    # ── 1. Append to global experiment_log.json ──────────────────
    log_path = os.path.join(config.LOG_DIR, "experiment_log.json")
    existing = []
    if os.path.exists(log_path):
        with open(log_path) as f:
            try:
                existing = json.load(f)
            except json.JSONDecodeError:
                existing = []
    existing.append(record)
    with open(log_path, "w") as f:
        json.dump({"runs": existing}, f, indent=2)

    # ── 2. Write per-run CSV ─────────────────────────────────────
    flat = {
        "run_id"           : record["run_id"],
        "run_name"         : record["run_name"],
        "timestamp"        : record["timestamp"],
        "timesteps"        : record["timesteps"],
        "avg_reward"       : record["avg_reward"],
        "total_return_pct" : record["total_return_pct"],
        "sharpe"           : record["sharpe"],
        "max_drawdown_pct" : record["max_drawdown_pct"],
        "win_rate_pct"     : record["win_rate_pct"],
    }
    # Flatten hyperparams
    for k, v in hyperparams.items():
        flat[f"hp_{k}"] = v

    csv_path = os.path.join(config.LOG_DIR, f"results_{run_id}.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(flat.keys()))
        writer.writeheader()
        writer.writerow(flat)

    logger.info(f"Experiment logged → {csv_path} | {log_path}")
    return record


# ── Convenience: write a placeholder run for demo/testing ────────
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    demo_id = generate_run_id("demo")
    log_run(
        run_id           = demo_id,
        run_name         = "demo_run",
        timesteps        = 80_000,
        avg_reward       = 0.12,
        total_return_pct = 8.5,
        sharpe           = 0.87,
        max_drawdown_pct = 14.2,
        win_rate_pct     = 53.1,
        hyperparams      = {
            "learning_rate"  : 3e-4,
            "n_steps"        : 512,
            "batch_size"     : 128,
            "n_epochs"       : 5,
            "gamma"          : 0.99,
            "gae_lambda"     : 0.95,
            "clip_range"     : 0.2,
            "ent_coef"       : 0.01,
            "total_timesteps": 80_000,
        },
    )
    print(f"Demo run logged: {demo_id}")
