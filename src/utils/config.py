"""
config.py
---------
Central configuration for DeepHedgeX experiments.

Override any value here or pass kwargs to individual pipeline functions.
"""

# ── Option parameters ─────────────────────────────────────────────────────
OPTION_TYPE   : str   = "call"
STRIKE        : float = 2_570_000.0   # in paisa (matches raw data units)
RISK_FREE_RATE: float = 0.05          # annualised
SIGMA_GBM     : float = 0.60          # volatility used for GBM simulation

# ── Simulation ────────────────────────────────────────────────────────────
NUM_PATHS     : int   = 1_000
RANDOM_SEED   : int   = 42
TEST_SIZE     : float = 0.20          # fraction reserved for test set

# ── Transaction costs ─────────────────────────────────────────────────────
TRANSACTION_COST_RATE: float = 0.0   # set > 0 to enable (e.g. 0.001)

# ── Model ─────────────────────────────────────────────────────────────────
NUM_DENSE_UNITS : int   = 32
EPOCHS          : int   = 100
BATCH_SIZE      : int   = 32
LEARNING_RATE   : float = 1e-3
CVAR_ALPHA      : float = 0.05        # tail probability for CVaR loss

# ── Paths ─────────────────────────────────────────────────────────────────
DATA_DIR    : str = "data/"
RESULTS_DIR : str = "results/"
PLOTS_DIR   : str = "results/plots/"
REPORTS_DIR : str = "results/reports/"
