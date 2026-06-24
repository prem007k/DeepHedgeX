"""
main.py
-------
DeepHedgeX — full pipeline entry point.

Run from the repository root:
    python main.py

Steps
-----
1.  Simulate GBM price paths (Monte Carlo)
2.  Compute Black-Scholes prices & deltas for each path/timestep
3.  Train/test split (80/20)
4.  Train deep hedger with CVaR objective
5.  Evaluate both strategies on the test set
6.  Print benchmark report and save plots to results/
"""

import os
import numpy as np
from sklearn.model_selection import train_test_split

from src.utils.config import (
    OPTION_TYPE, STRIKE, RISK_FREE_RATE, SIGMA_GBM,
    NUM_PATHS, RANDOM_SEED, TEST_SIZE,
    TRANSACTION_COST_RATE,
    NUM_DENSE_UNITS, EPOCHS, BATCH_SIZE, LEARNING_RATE, CVAR_ALPHA,
    PLOTS_DIR, REPORTS_DIR,
)
from src.data.simulation import generate_gbm_paths
from src.data.features   import build_bs_features
from src.models.deep_hedger import (
    build_model, train as train_model, predict_deltas, compute_pnl,
)
from src.evaluation.metrics   import summary_table
from src.evaluation.reporting import (
    plot_pnl_distributions, plot_risk_comparison, print_benchmark_report,
)

import tensorflow as tf


def run_pipeline(
    S0: float = 23_000.0,
    T: float  = None,          # inferred from data when None
    num_steps: int = 300,
) -> None:
    os.makedirs(PLOTS_DIR,   exist_ok=True)
    os.makedirs(REPORTS_DIR, exist_ok=True)

    # ── 1. Simulate paths ──────────────────────────────────────────────────
    if T is None:
        # Default: ~5 hours of trading = 1 day ≈ 1/252 year
        T = num_steps / (252 * 375)   # 375 trading minutes/day

    print(f"[1/5] Generating {NUM_PATHS} GBM paths  (S0={S0}, σ={SIGMA_GBM}, T={T:.4f} yr) …")
    paths = generate_gbm_paths(
        S0=S0, mu=RISK_FREE_RATE, sigma=SIGMA_GBM,
        T=T, num_steps=num_steps, num_paths=NUM_PATHS, seed=RANDOM_SEED,
    )

    # ── 2. Black-Scholes features ──────────────────────────────────────────
    print("[2/5] Computing Black-Scholes prices & deltas …")
    _, bs_deltas = build_bs_features(
        paths, K=STRIKE, r=RISK_FREE_RATE,
        sigma=SIGMA_GBM, T_total=T, option_type=OPTION_TYPE,
    )

    # ── 3. Train/test split ────────────────────────────────────────────────
    print("[3/5] Splitting data …")
    S_train, S_test, BSD_train, BSD_test = train_test_split(
        paths, bs_deltas, test_size=TEST_SIZE, random_state=RANDOM_SEED,
    )

    # ── 4. Train deep hedger ───────────────────────────────────────────────
    print(f"[4/5] Training Deep Hedger for {EPOCHS} epochs …")
    model = build_model(num_units=NUM_DENSE_UNITS)
    train_model(
        model, S_train, BSD_train,
        K=STRIKE, option_type=OPTION_TYPE,
        transaction_cost_rate=TRANSACTION_COST_RATE,
        epochs=EPOCHS, batch_size=BATCH_SIZE,
        learning_rate=LEARNING_RATE, alpha=CVAR_ALPHA,
    )

    # ── 5. Evaluate ────────────────────────────────────────────────────────
    print("[5/5] Evaluating strategies on test set …")
    K_tf = tf.constant(STRIKE, dtype=tf.float32)

    # Deep Hedger
    dh_deltas_test = predict_deltas(model, S_test, BSD_test)
    dh_pnl_test    = compute_pnl(
        tf.constant(S_test, tf.float32),
        tf.constant(dh_deltas_test, tf.float32),
        K_tf, OPTION_TYPE, TRANSACTION_COST_RATE,
    ).numpy()

    # Deep Hedger (train, for distribution plot)
    dh_deltas_train = predict_deltas(model, S_train, BSD_train)
    dh_pnl_train    = compute_pnl(
        tf.constant(S_train, tf.float32),
        tf.constant(dh_deltas_train, tf.float32),
        K_tf, OPTION_TYPE, TRANSACTION_COST_RATE,
    ).numpy()

    # Black-Scholes
    bs_pnl_test = compute_pnl(
        tf.constant(S_test,   tf.float32),
        tf.constant(BSD_test, tf.float32),
        K_tf, OPTION_TYPE, TRANSACTION_COST_RATE,
    ).numpy()

    bs_pnl_train = compute_pnl(
        tf.constant(S_train,   tf.float32),
        tf.constant(BSD_train, tf.float32),
        K_tf, OPTION_TYPE, TRANSACTION_COST_RATE,
    ).numpy()

    # ── 6. Report & plots ──────────────────────────────────────────────────
    metrics = [
        summary_table(bs_pnl_test, "Black-Scholes (Test)"),
        summary_table(dh_pnl_test, "Deep Hedger (Test)"),
    ]
    print_benchmark_report(metrics)

    plot_pnl_distributions(
        dh_pnl_train, bs_pnl_train,
        dh_pnl_test,  bs_pnl_test,
        save_path=os.path.join(PLOTS_DIR, "pnl_distributions.png"),
    )
    plot_risk_comparison(
        dh_pnl_test, bs_pnl_test,
        save_path=os.path.join(PLOTS_DIR, "risk_comparison.png"),
    )

    print("\nDone. Results saved to", PLOTS_DIR)


if __name__ == "__main__":
    run_pipeline()
