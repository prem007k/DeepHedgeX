"""
deep_hedger.py
--------------
Neural-network-based hedge ratio predictor trained with a CVaR loss.

Architecture: a single-step feedforward network that, at each time step t,
consumes (S_t, BS_delta_t, delta_{t-1}) and outputs the new hedge ratio delta_t.
The recurrence is explicit: delta_{t-1} is passed as an input feature rather
than maintained inside an RNN cell, keeping the computational graph simple and
fully transparent.

Reference:
    Buehler et al. (2019). "Deep Hedging."
    Quantitative Finance, 19(8), 1271-1291.
"""

import numpy as np
import tensorflow as tf
from tensorflow.keras.layers import Input, Dense, Concatenate
from tensorflow.keras.models import Model


# ---------------------------------------------------------------------------
# Model factory
# ---------------------------------------------------------------------------

def build_model(num_units: int = 32) -> Model:
    """
    Build a single-step deep hedger network.

    Inputs (all shape (batch, 1)):
        s_input      — current underlying price S_t
        bs_delta_in  — Black-Scholes delta at time t
        prev_delta   — hedge position held from t-1

    Output (shape (batch, 1)):
        delta_t      — new hedge ratio, clipped to [-1, 1] via tanh
    """
    s_input     = Input(shape=(1,), name="S_t")
    bs_delta_in = Input(shape=(1,), name="BS_delta_t")
    prev_delta  = Input(shape=(1,), name="delta_prev")

    x = Concatenate()([s_input, bs_delta_in, prev_delta])
    x = Dense(num_units, activation="tanh")(x)
    delta_out = Dense(1, activation="tanh", name="delta_t")(x)

    return Model(inputs=[s_input, bs_delta_in, prev_delta], outputs=delta_out)


# ---------------------------------------------------------------------------
# Loss functions
# ---------------------------------------------------------------------------

@tf.function
def compute_pnl(
    S_paths: tf.Tensor,
    deltas: tf.Tensor,
    K: tf.Tensor,
    option_type: str = "call",
    transaction_cost_rate: float = 0.0,
) -> tf.Tensor:
    """
    Compute terminal P&L for each path.

    P&L = -Payoff(S_T) + Σ_t delta_t * (S_{t+1} - S_t) - TransactionCosts

    Parameters
    ----------
    S_paths : tf.Tensor, shape (batch, T+1)
    deltas  : tf.Tensor, shape (batch, T+1)
    K       : tf.Tensor, scalar — strike price
    option_type : str
    transaction_cost_rate : float — proportional cost per unit traded

    Returns
    -------
    tf.Tensor, shape (batch,) — terminal P&L per path
    """
    S_paths = tf.cast(S_paths, tf.float32)
    deltas  = tf.cast(deltas,  tf.float32)
    K       = tf.cast(K,       tf.float32)

    if len(deltas.shape) == 3:
        deltas = tf.squeeze(deltas, axis=-1)

    price_changes       = S_paths[:, 1:] - S_paths[:, :-1]
    trading_pnl         = tf.reduce_sum(deltas[:, :-1] * price_changes, axis=1)

    S_T = S_paths[:, -1]
    if option_type == "call":
        payoff = tf.maximum(0.0, S_T - K)
    else:
        payoff = tf.maximum(0.0, K - S_T)

    # Transaction costs: proportional to |Δδ| * S
    delta_changes = tf.abs(deltas[:, 1:] - deltas[:, :-1])
    tc = tf.reduce_sum(delta_changes * S_paths[:, 1:] * transaction_cost_rate, axis=1)

    return -payoff + trading_pnl - tc


@tf.function
def cvar_loss(pnl: tf.Tensor, alpha: float = 0.05) -> tf.Tensor:
    """
    CVaR (Expected Shortfall) loss at confidence level alpha.

    Minimising CVaR penalises the expected loss in the worst-alpha fraction
    of scenarios, which encourages the hedger to reduce tail risk.
    """
    sorted_pnl = tf.sort(pnl)
    n          = tf.cast(tf.shape(sorted_pnl)[0], tf.float32)
    k          = tf.cast(tf.floor(n * alpha), tf.int32)
    tail       = sorted_pnl[: k + 1]
    return -tf.reduce_mean(tail)


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train(
    model: Model,
    S_train: np.ndarray,
    BS_deltas_train: np.ndarray,
    K: float,
    option_type: str = "call",
    transaction_cost_rate: float = 0.0,
    epochs: int = 100,
    batch_size: int = 32,
    learning_rate: float = 1e-3,
    alpha: float = 0.05,
    verbose: bool = True,
) -> list[float]:
    """
    Train the deep hedger with a CVaR objective.

    Returns a list of per-epoch mean CVaR loss values.
    """
    optimizer   = tf.keras.optimizers.Adam(learning_rate=learning_rate)
    K_tf        = tf.constant(K, dtype=tf.float32)
    num_steps   = S_train.shape[1]
    epoch_losses = []

    dataset = (
        tf.data.Dataset.from_tensor_slices((S_train, BS_deltas_train))
        .shuffle(len(S_train), seed=42)
        .batch(batch_size)
    )

    for epoch in range(epochs):
        running = tf.keras.metrics.Mean()
        for batch_S, batch_BS in dataset:
            with tf.GradientTape() as tape:
                ta = tf.TensorArray(tf.float32, size=num_steps, dynamic_size=False)
                delta_prev = tf.zeros((tf.shape(batch_S)[0], 1), dtype=tf.float32)

                for t in range(num_steps):
                    S_t      = tf.expand_dims(batch_S[:, t],   -1)
                    BSD_t    = tf.expand_dims(batch_BS[:, t],  -1)
                    delta_t  = model([S_t, BSD_t, delta_prev])
                    ta       = ta.write(t, delta_t)
                    delta_prev = delta_t

                deltas = tf.squeeze(tf.transpose(ta.stack(), [1, 0, 2]), axis=-1)
                pnl    = compute_pnl(batch_S, deltas, K_tf,
                                     option_type, transaction_cost_rate)
                loss   = cvar_loss(pnl, alpha=alpha)

            grads = tape.gradient(loss, model.trainable_variables)
            optimizer.apply_gradients(zip(grads, model.trainable_variables))
            running.update_state(loss)

        epoch_loss = float(running.result())
        epoch_losses.append(epoch_loss)
        if verbose and (epoch + 1) % 10 == 0:
            print(f"  Epoch {epoch+1:3d}/{epochs}  CVaR Loss: {epoch_loss:.4f}")

    return epoch_losses


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------

def predict_deltas(
    model: Model,
    S_paths: np.ndarray,
    BS_deltas: np.ndarray,
) -> np.ndarray:
    """
    Roll the model forward through each path and return predicted delta sequences.

    Returns
    -------
    np.ndarray, shape (num_paths, num_steps)
    """
    num_paths, num_steps = S_paths.shape
    all_deltas = np.zeros((num_paths, num_steps))

    for i in range(num_paths):
        delta_prev = np.zeros((1, 1), dtype=np.float32)
        for t in range(num_steps):
            S_t   = np.array([[S_paths[i, t]]],   dtype=np.float32)
            BSD_t = np.array([[BS_deltas[i, t]]], dtype=np.float32)
            d     = model([S_t, BSD_t, delta_prev]).numpy()
            all_deltas[i, t] = d[0, 0]
            delta_prev = d

    return all_deltas
