# DeepHedgeX

**A neural-network-based option hedging framework for benchmarking Deep Hedging against Black-Scholes Delta Hedging under transaction costs.**

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![TensorFlow 2.13+](https://img.shields.io/badge/TensorFlow-2.13%2B-orange.svg)](https://www.tensorflow.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

---

## Overview

DeepHedgeX implements and benchmarks two European option hedging strategies:

| Strategy | Description |
|---|---|
| **Black-Scholes Delta Hedging** | Model-driven, uses the closed-form BS delta to rebalance continuously |
| **Deep Hedger** | Data-driven, trains a feedforward neural network to minimise CVaR over Monte Carlo price paths |

The project focuses on **implementing, benchmarking, and evaluating** both strategies under realistic conditions — specifically discrete rebalancing and proportional transaction costs — using NIFTY options data as the empirical grounding for simulation parameters.

> **Note:** This project does **not** claim that Deep Hedging universally outperforms Black-Scholes. Both strategies incur losses under the evaluation setup. The Deep Hedger achieves a better Sharpe ratio due to its adaptive tail-risk minimisation objective, while Black-Scholes produces tighter, more stable P&L distributions. The trade-offs are documented transparently in the benchmark results below.

---

## Repository Structure

```
DeepHedgeX/
├── src/
│   ├── models/
│   │   ├── black_scholes.py     # BS pricing, Greeks, IV solver
│   │   └── deep_hedger.py       # Neural-network hedger + CVaR training loop
│   ├── data/
│   │   ├── simulation.py        # GBM path generation (Monte Carlo)
│   │   ├── features.py          # Feature construction & normalisation
│   │   └── loader.py            # NIFTY options CSV data loader
│   ├── evaluation/
│   │   ├── metrics.py           # VaR, CVaR, RMSE, Sharpe Ratio
│   │   └── reporting.py         # Benchmark plots & comparison tables
│   └── utils/
│       └── config.py            # Central experiment configuration
├── notebooks/
│   └── DeepHedgeX_Analysis.ipynb   # Full walkthrough notebook
├── data/
│   └── sample/                  # Sample NIFTY minute-bar CSVs
├── results/
│   ├── plots/                   # Generated figures
│   └── reports/                 # Benchmark tables
├── tests/
│   ├── test_black_scholes.py
│   └── test_metrics.py
├── main.py                      # End-to-end pipeline entry point
├── requirements.txt
└── README.md
```

---

## Methodology

### 1. Data & Simulation

Real NIFTY options minute-bar data (non-expiry and expiry-day) is used to:
- Extract implied volatility and calibrate the simulation volatility parameter
- Observe real-world option price dynamics and bid-ask structure

Synthetic training data is generated via **Geometric Brownian Motion** under the risk-neutral measure:

```
S_{t+dt} = S_t · exp((r - σ²/2)·dt + σ·√dt·Z),    Z ~ N(0,1)
```

1,000 independent paths are simulated over the option's life, split 80/20 for training and testing.

### 2. Black-Scholes Delta Hedger

At each time step the hedge ratio is set to the analytical Black-Scholes delta:

```
Δ_t = N(d₁),   d₁ = [ln(S/K) + (r + σ²/2)T] / (σ√T)
```

This provides a strong analytical baseline for comparison.

### 3. Deep Hedger

A feedforward network consumes three inputs at each time step:

| Input | Description |
|---|---|
| `S_t` | Current underlying price |
| `Δ_BS(t)` | Black-Scholes delta (informational feature) |
| `δ_{t-1}` | Previous hedge position (enables sequential learning) |

The network outputs `δ_t ∈ [-1, 1]` (tanh activation). It is trained end-to-end to minimise **CVaR at the 5% tail** across all Monte Carlo paths — directly optimising for tail-risk reduction rather than pointwise prediction accuracy.

### 4. P&L and Transaction Costs

Terminal P&L for each path is:

```
PL_T = -Payoff(S_T) + Σ_t δ_t·(S_{t+1} - S_t) - C_T(δ)
```

where `C_T(δ) = Σ_t |δ_t - δ_{t-1}| · S_t · κ` and `κ` is the transaction cost rate.

---

## Benchmark Results

Results are from the DeepHedgeX modular implementation on the **test set** (200 simulated paths, σ = 0.6, r = 0.05).

| Metric | Black-Scholes | Deep Hedger |
|---|---|---|
| Mean PnL | −18,775.5 | −18,316.3 |
| PnL Std Dev | 858.4 | 41,637.1 |
| Hedging RMSE | 18,795.1 | 45,487.8 |
| VaR (95%) | −20,398.6 | −73,480.9 |
| CVaR (95%) | −20,923.6 | −82,753.2 |
| Total Transaction Cost | 1,677.96 | 1,042.87 |
| Sharpe Ratio | −21.87 | −0.44 |

**Key observations:**

- **Black-Scholes** produces a tight, low-variance P&L distribution. Its VaR and CVaR are far better in absolute terms — the analytical delta is an effective hedge under the GBM model it was designed for.
- **Deep Hedger** achieves a ~2.4% improvement in mean P&L and ~37.8% lower total transaction costs, reflecting its learned preference for less frequent rebalancing. Its Sharpe ratio (−0.44 vs −21.87) indicates better risk-adjusted performance relative to its own volatility.
- The Deep Hedger's **high P&L variance** reflects that it is optimising for the CVaR tail rather than variance minimisation. Under a GBM world where Black-Scholes assumptions hold exactly, the analytical strategy has a natural advantage.

---

## Quickstart

```bash
# 1. Clone
git clone https://github.com/<your-username>/DeepHedgeX.git
cd DeepHedgeX

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the full pipeline
python main.py

# 4. Run tests
pytest tests/ -v
```

Results (plots + benchmark table) will be saved to `results/`.

---

## Configuration

All experiment parameters are centralised in `src/utils/config.py`:

```python
OPTION_TYPE           = "call"
STRIKE                = 2_570_000.0   # in paisa
RISK_FREE_RATE        = 0.05
SIGMA_GBM             = 0.60
NUM_PATHS             = 1_000
TRANSACTION_COST_RATE = 0.0           # set > 0 to enable costs
EPOCHS                = 100
CVAR_ALPHA            = 0.05
```

---

## Technical Stack

| Component | Technology |
|---|---|
| Neural network | TensorFlow / Keras |
| Numerical computing | NumPy, SciPy |
| Data processing | Pandas |
| Visualisation | Matplotlib, Seaborn |
| Testing | pytest |

---

## References

- Buehler, H., Gonon, L., Teichmann, J., & Wood, B. (2019). [Deep Hedging](https://arxiv.org/abs/1802.03042). *Quantitative Finance*, 19(8), 1271–1291.
- Black, F., & Scholes, M. (1973). The Pricing of Options and Corporate Liabilities. *Journal of Political Economy*, 81(3), 637–654.
- Rockafellar, R. T., & Uryasev, S. (2000). Optimization of Conditional Value-at-Risk. *Journal of Risk*, 2(3), 21–41.

---

## License

MIT License. See [LICENSE](LICENSE) for details.
