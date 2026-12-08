# src/data_loader.py

import os
import re
import json
import numpy as np


def _infer_TKS(data_dir: str):
    """
    Infer T, K, S from a file named like:
    X_feat_train_T48_K6_S6.npy
    """
    pattern = re.compile(r"X_feat_train_T(\d+)_K(\d+)_S(\d+)\.npy")
    for fn in os.listdir(data_dir):
        m = pattern.match(fn)
        if m:
            T = int(m.group(1))
            K = int(m.group(2))
            S = int(m.group(3))
            return T, K, S
    raise FileNotFoundError(
        f"Could not find any X_feat_train_T*_K*_S*.npy in {data_dir}"
    )


def load_dataset(data_dir: str):
    """
    Load preprocessed numpy data and scaling stats from `data_dir`.

    Returned shapes (after axis reordering):

      X_feat_train: (N_train, T, lat, lon, feat)
      X_feat_val:   (N_val,   T, lat, lon, feat)
      X_feat_test:  (N_test,  T, lat, lon, feat)

      X_load_*: (N_*, T)
      Y_load_*: (N_*, K)

      X_full: (time, lat, lon, feat)
      Y_full_norm: (time,)

    Also returns T, K, S and scaling_stats.
    """
    # -------- infer T, K, S --------
    T, K, S = _infer_TKS(data_dir)

    # -------- windowed arrays --------
    X_feat_train = np.load(os.path.join(data_dir, f"X_feat_train_T{T}_K{K}_S{S}.npy"))
    X_feat_val   = np.load(os.path.join(data_dir, f"X_feat_val_T{T}_K{K}_S{S}.npy"))
    X_feat_test  = np.load(os.path.join(data_dir, f"X_feat_test_T{T}_K{K}_S{S}.npy"))

    X_load_train = np.load(os.path.join(data_dir, f"X_load_train_T{T}_K{K}_S{S}.npy"))
    X_load_val   = np.load(os.path.join(data_dir, f"X_load_val_T{T}_K{K}_S{S}.npy"))
    X_load_test  = np.load(os.path.join(data_dir, f"X_load_test_T{T}_K{K}_S{S}.npy"))

    Y_load_train = np.load(os.path.join(data_dir, f"Y_load_train_T{T}_K{K}_S{S}.npy"))
    Y_load_val   = np.load(os.path.join(data_dir, f"Y_load_val_T{T}_K{K}_S{S}.npy"))
    Y_load_test  = np.load(os.path.join(data_dir, f"Y_load_test_T{T}_K{K}_S{S}.npy"))

    # -------- full continuous series --------
    # originally saved as (lat, lon, feat, time)
    X_full = np.load(os.path.join(data_dir, "X_top3meteo_Zscore_lat_lon_feat_time.npy"))
    Y_full_norm = np.load(os.path.join(data_dir, "Y_load_Zscore_time.npy"))

    # move time axis first for X_full: (time, lat, lon, feat)
    # original: (lat, lon, feat, time)
    X_full = np.moveaxis(X_full, -1, 0)

    # -------- reorder windowed feature tensors --------
    # original X_feat_* shape: (N, lat, lon, feat, T)
    # desired shape:           (N, T,  lat, lon, feat)
    X_feat_train = np.moveaxis(X_feat_train, -1, 1)
    X_feat_val   = np.moveaxis(X_feat_val,   -1, 1)
    X_feat_test  = np.moveaxis(X_feat_test,  -1, 1)

    # X_load_*, Y_load_* already in (N, T) / (N, K); no axis change needed

    # -------- scaling statistics --------
    with open(os.path.join(data_dir, "scaling_stats.json"), "r") as f:
        scaling_stats = json.load(f)

    data = {
        "T": T,
        "K": K,
        "S": S,
        "X_feat_train": X_feat_train,
        "X_feat_val": X_feat_val,
        "X_feat_test": X_feat_test,
        "X_load_train": X_load_train,
        "X_load_val": X_load_val,
        "X_load_test": X_load_test,
        "Y_load_train": Y_load_train,
        "Y_load_val": Y_load_val,
        "Y_load_test": Y_load_test,
        "X_full": X_full,
        "Y_full_norm": Y_full_norm,
        "scaling_stats": scaling_stats,
    }

    return data
