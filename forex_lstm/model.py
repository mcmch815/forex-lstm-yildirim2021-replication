"""LSTM model and evaluation utilities for the paper replication.

The paper does not document the network architecture, lookback window,
optimizer or scaling, so these are explicit choices here:
  - lookback window of 10 days (matches the longest short-period indicator)
  - single LSTM(64) + Dropout(0.2) + Dense(3, softmax)
  - Adam(1e-3), categorical cross-entropy, batch size 32
  - MinMax scaling fitted on the training split only
"""

import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import tensorflow as tf
from tensorflow import keras

from .data import NOACT, DEC, INC

WINDOW = 10


def set_seeds(seed):
    np.random.seed(seed)
    tf.random.set_seed(seed)


def build_model(n_features, units=64, dropout=0.2):
    model = keras.Sequential([
        keras.layers.Input(shape=(WINDOW, n_features)),
        keras.layers.LSTM(units),
        keras.layers.Dropout(dropout),
        keras.layers.Dense(3, activation="softmax"),
    ])
    model.compile(optimizer=keras.optimizers.Adam(1e-3),
                  loss="sparse_categorical_crossentropy")
    return model


def train_model(X_train, y_train, epochs, seed=42):
    set_seeds(seed)
    model = build_model(X_train.shape[-1])
    model.fit(X_train, y_train, epochs=epochs, batch_size=32,
              shuffle=True, verbose=0)
    return model


def train_model_v2(X_fit, y_fit, X_val, y_val, seed=42, units=32,
                   dropout=0.3, max_epochs=400, patience=30):
    """Improved training: explicit chronological validation set, early
    stopping, class weights."""
    set_seeds(seed)
    counts = np.bincount(y_fit, minlength=3).astype(float)
    class_weight = {c: len(y_fit) / (3 * counts[c]) for c in range(3)}

    model = build_model(X_fit.shape[-1], units=units, dropout=dropout)
    model.fit(X_fit, y_fit, validation_data=(X_val, y_val),
              epochs=max_epochs, batch_size=32, shuffle=True, verbose=0,
              class_weight=class_weight,
              callbacks=[keras.callbacks.EarlyStopping(
                  monitor="val_loss", patience=patience,
                  restore_best_weights=True)])
    return model


def apply_confidence(probs, min_conf):
    """Predictions with low-confidence trades demoted to no_action."""
    preds = probs.argmax(axis=1)
    preds[probs.max(axis=1) < min_conf] = NOACT
    return preds


def tune_confidence(probs_val, y_val, diffs_val, min_trades=15,
                    grid=(0.0, 0.40, 0.45, 0.50, 0.55, 0.60)):
    """Pick the confidence cutoff maximizing validation profit_accuracy,
    requiring a minimum number of validation trades. 0.0 = no filter;
    it is also the fallback when no cutoff yields enough trades (an
    underfit model can put its max softmax below any positive cutoff)."""
    best_conf, best_acc = 0.0, -1.0
    for conf in grid:
        acc, ntr = profit_accuracy(apply_confidence(probs_val, conf),
                                   y_val, diffs_val)
        if ntr >= min_trades and acc > best_acc:
            best_acc, best_conf = acc, conf
    return best_conf


def profit_accuracy(preds, y_true, diffs):
    """Paper's profit_accuracy: over predicted inc/dec only ("transactions").

    A prediction of inc/dec whose true class is no_action still counts as
    correct when the sub-threshold move went in the predicted direction.
    """
    trades = preds != NOACT
    n_trades = int(trades.sum())
    if n_trades == 0:
        return float("nan"), 0
    p, t, d = preds[trades], y_true[trades], diffs[trades]
    direction_ok = np.where(p == INC, d > 0, d < 0)
    correct = (p == t) | ((t == NOACT) & direction_ok)
    return 100.0 * correct.mean(), n_trades


def hybrid_decisions(probs_me, probs_ti, mode="prob"):
    """Paper's rule-based combination of the two models' predictions.

    - either model predicts no_action       -> no_action
    - both agree                            -> that label
    - disagree (one says inc, other dec)    -> resolved per `mode`:
        "prob"  higher softmax confidence wins (the rule in the paper text)
        "me"    trust ME-LSTM (paper tables' "modification based on ME" column)
        "ti"    trust TI-LSTM (paper tables' "modification based on TI" column)
        "agree" no trade on disagreement (conservative variant)
    """
    pred_me = probs_me.argmax(axis=1)
    pred_ti = probs_ti.argmax(axis=1)

    out = np.full(len(pred_me), NOACT, dtype=int)
    agree = pred_me == pred_ti
    out[agree] = pred_me[agree]
    disagree = ~agree & (pred_me != NOACT) & (pred_ti != NOACT)
    if mode == "prob":
        use_me = probs_me.max(axis=1) > probs_ti.max(axis=1)
        out[disagree] = np.where(use_me[disagree], pred_me[disagree],
                                 pred_ti[disagree])
    elif mode == "me":
        out[disagree] = pred_me[disagree]
    elif mode == "ti":
        out[disagree] = pred_ti[disagree]
    # mode == "agree": leave disagreements as no_action
    return out
