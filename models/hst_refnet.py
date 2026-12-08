

import os
import gc
import json
import argparse

import numpy as np
import optuna
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tcn import TCN  # keras-tcn

from src.data_loader import load_dataset


# ============================================================
# edRVFL_SC (embedded implementation)
# ============================================================
class edRVFL_SC:
    def __init__(self, num_units, activation='relu',
                 lambda_=0.1, Lmax=3, deep_boosting=1.0):
        self.num_units = num_units
        self.activation = activation
        self.lambda_ = lambda_
        self.Lmax = Lmax
        self.db = deep_boosting

        self.weight_array = []
        self.beta_computed = []
        self.H_store_train = []
        self.H_store_test = []
        self.input_shape = None
        self.dtype = np.float32

        self.A_features_list = []
        self.D_features_list = []
        self.output_dim = None

    def _activate(self, x):
        if self.activation == 'relu':
            result = np.maximum(0, x)
        elif self.activation == 'sigmoid':
            x_clipped = np.clip(x, -100, 100)
            result = 1.0 / (1.0 + np.exp(-x_clipped))
        elif self.activation == 'tanh':
            result = np.tanh(x)
        elif self.activation == 'radbas':
            result = np.exp(-x ** 2)
        else:
            raise ValueError(f"Unsupported activation: {self.activation}")
        return result.astype(self.dtype)

    def _add_bias(self, X):
        if X.ndim == 3:
            ones = np.ones((*X.shape[:-1], 1), dtype=self.dtype)
        else:
            ones = np.ones((X.shape[0], 1), dtype=self.dtype)
        return np.concatenate([X.astype(self.dtype), ones], axis=-1)

    def _reshape_input(self, X):
        if X.ndim == 3:
            return X.reshape(X.shape[0], -1).astype(self.dtype)
        return X.astype(self.dtype)

    def train(self, X_train, Y_train):
        self.input_shape = X_train.shape
        X_flat = self._reshape_input(X_train)
        X_train = X_flat
        Y_train = Y_train.astype(self.dtype)
        self.output_dim = Y_train.shape[1]

        A = self._add_bias(X_train)
        self.H_store_train = []
        self.weight_array = []
        self.beta_computed = []
        self.A_features_list = []
        self.D_features_list = []

        for L in range(self.Lmax):
            current_A_features = A.shape[1]
            self.A_features_list.append(current_A_features)

            W = np.random.randn(current_A_features,
                                self.num_units).astype(self.dtype)
            self.weight_array.append(W)

            H = self._activate(A @ W)
            H *= self.db if L == 0 else self.db / (self.Lmax - L + 1)
            self.H_store_train.append(H)

            if L == 0:
                D = np.concatenate([X_train, H], axis=1)
            else:
                prev_features = (
                    self.H_store_train[L - 2]
                    if L >= 2
                    else np.empty((X_train.shape[0], 0), dtype=self.dtype)
                )
                D = np.concatenate(
                    [
                        self._add_bias(X_train),
                        H,
                        prev_features,
                    ],
                    axis=1,
                )

            self.D_features_list.append(D.shape[1])

            if D.shape[0] < D.shape[1]:
                beta = (
                    D.T
                    @ np.linalg.inv(
                        D @ D.T + self.lambda_ *
                        np.eye(D.shape[0], dtype=self.dtype)
                    )
                    @ Y_train
                )
            else:
                beta = (
                    np.linalg.inv(
                        D.T @ D + self.lambda_ *
                        np.eye(D.shape[1], dtype=self.dtype)
                    )
                    @ D.T
                    @ Y_train
                )
            self.beta_computed.append(beta.astype(self.dtype))

            if L > 1:
                A = np.concatenate(
                    [
                        self._add_bias(X_train),
                        H,
                        self.H_store_train[L - 2],
                    ],
                    axis=1,
                )
            else:
                A = np.concatenate([self._add_bias(X_train), H], axis=1)

        return self

    def _get_model_size(self):
        if not self.beta_computed:
            return 0, 0

        total_params = 0
        total_flops = 0
        activation_cost = 4 if self.activation == 'sigmoid' else 1

        print("\nLayer-wise FLOPs Breakdown:")
        print(
            f"{'Layer':<6} {'Input Dim':<10} {'D Features':<10} "
            f"{'W FLOPs':<12} {'Act FLOPs':<12} {'Beta FLOPs':<12}"
        )

        for L in range(self.Lmax):
            A_features = self.A_features_list[L]
            D_features = self.D_features_list[L]
            num_units = self.num_units

            w_flops = 2 * A_features * num_units
            act_flops = num_units * activation_cost
            beta_flops = 2 * D_features * self.output_dim

            total_flops += w_flops + act_flops + beta_flops
            total_params += (A_features * num_units) + (D_features *
                                                        self.output_dim)

            print(
                f"{L:<6} {A_features:<10} {D_features:<10} "
                f"{w_flops:<12,} {act_flops:<12,} {beta_flops:<12,}"
            )

        print("\nTotal Calculations:")
        print(f"Parameters: {total_params:,}")
        print(f"FLOPs: {total_flops:,}")
        return total_params, int(total_flops)

    def predict(self, X_test):
        X_flat = self._reshape_input(X_test)
        X_test = X_flat
        A_test = self._add_bias(X_test)
        self.H_store_test = []
        predictions = []

        for L in range(self.Lmax):
            W = self.weight_array[L]
            H = self._activate(A_test @ W)
            H *= self.db if L == 0 else self.db / (self.Lmax - L + 1)
            self.H_store_test.append(H)

            if L == 0:
                D_test = np.concatenate([X_test, H], axis=1)
            else:
                prev_features = (
                    self.H_store_test[L - 2]
                    if L >= 2
                    else np.empty((X_test.shape[0], 0), dtype=self.dtype)
                )
                D_test = np.concatenate(
                    [
                        self._add_bias(X_test),
                        H,
                        prev_features,
                    ],
                    axis=1,
                )

            predictions.append(D_test @ self.beta_computed[L])

            if L > 1:
                A_test = np.concatenate(
                    [
                        self._add_bias(X_test),
                        H,
                        self.H_store_test[L - 2],
                    ],
                    axis=1,
                )
            else:
                A_test = np.concatenate([self._add_bias(X_test), H], axis=1)

        return np.mean(predictions, axis=0)


# ============================================================
# Helper functions
# ============================================================
def prepare_tcn_input(X_feat, X_load):
    """
    X_feat: (N, T, H, W, C)
    X_load: (N, T)
    -> (N, T, F+1)
    """
    N, T, H, W, C = X_feat.shape
    F = H * W * C
    X_flat = X_feat.reshape(N, T, F)
    X_load_exp = np.expand_dims(X_load, -1)
    X_comb = np.concatenate([X_flat, X_load_exp], axis=-1)
    return X_comb.astype(np.float32)


def sanitize_arrays(*arrays):
    out = []
    for a in arrays:
        a = np.nan_to_num(a, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        out.append(a)
    return out if len(out) > 1 else out[0]


def build_tcn_model(input_dim, T, K, params, loss_fn="mse", name_suffix=""):
    """
    TCN with hyperparameters in params:
      num_dilations, kernel_size, tcn_activation,
      dropout_rate, use_skip_connections,
      dense_units, dense_activation.
    """
    nb_filters = 64
    nb_stacks = 1

    num_dilations = params["num_dilations"]
    kernel_size = params["kernel_size"]
    tcn_activation = params["tcn_activation"]
    dropout_rate = params["dropout_rate"]
    use_skip = params["use_skip_connections"]
    dense_units = params["dense_units"]
    dense_activation = params["dense_activation"]

    dilations = [2 ** i for i in range(num_dilations)]

    inp = keras.Input(shape=(T, input_dim), name=f"input_seq{name_suffix}")
    x = TCN(
        nb_filters=nb_filters,
        kernel_size=kernel_size,
        nb_stacks=nb_stacks,
        dilations=dilations,
        padding="causal",
        use_skip_connections=use_skip,
        dropout_rate=dropout_rate,
        return_sequences=False,
        activation=tcn_activation,
        name=f"tcn_block{name_suffix}",
    )(inp)
    x = layers.Dense(
        dense_units,
        activation=dense_activation,
        name=f"dense_head{name_suffix}",
    )(x)
    out = layers.Dense(K, activation="linear",
                       name=f"forecast{name_suffix}")(x)

    model = keras.Model(inputs=inp, outputs=out,
                        name=f"tcn_forecaster{name_suffix}")
    optimizer = keras.optimizers.Adam(learning_rate=1e-3, clipnorm=1.0)
    model.compile(optimizer=optimizer, loss=loss_fn, metrics=["mse"])
    return model


def mse_np(a, b):
    return float(np.mean((a - b) ** 2))


def compute_hard_example_weights(y_true, y_pred,
                                 alpha=2.0, floor=0.5, ceil=3.0):
    """
    y_true, y_pred: (N, K)
    per-sample MSE -> standardize -> exp(alpha*z)
    then clip and normalize to mean ~1.
    Higher loss => higher weight.
    """
    eps = 1e-8
    per_sample_mse = np.mean((y_true - y_pred) ** 2, axis=1)  # (N,)

    mu = per_sample_mse.mean()
    sigma = per_sample_mse.std() + eps
    z = (per_sample_mse - mu) / sigma

    w = np.exp(alpha * z).astype(np.float32)
    w = np.clip(w, floor, ceil)
    w /= (w.mean() + eps)

    print("\nHard-example weighting stats:")
    print(f"  MSE: min={per_sample_mse.min():.4e}, "
          f"max={per_sample_mse.max():.4e}, "
          f"mean={per_sample_mse.mean():.4e}")
    print(f"  Weights: min={w.min():.4f}, "
          f"max={w.max():.4f}, mean={w.mean():.4f}")
    return w


def predict_cpu_in_chunks(model, X, chunk_size=512):
    """
    Run prediction on CPU in smaller chunks to avoid GPU OOM.
    """
    n = X.shape[0]
    preds_list = []
    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        x_batch = X[start:end]
        with tf.device("/CPU:0"):
            preds = model.predict(
                x_batch, batch_size=min(64, end - start), verbose=0
            )
        preds_list.append(preds.astype(np.float32))
    return np.concatenate(preds_list, axis=0)


# ============================================================
# Optuna helpers
# ============================================================
