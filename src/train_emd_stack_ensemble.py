# # src/train_emd_stack_ensemble.py

# import os
# import argparse
# import json
# from typing import Tuple

# import numpy as np
# import tensorflow as tf
# from tensorflow import keras
# from tensorflow.keras import layers

# from src.data_loader import load_dataset

# # ----------------------------------------------------------------------
# # Utils
# # ----------------------------------------------------------------------


# def sanitize_arrays(*arrays):
#     """Replace NaN/±inf with 0 and cast to float32."""
#     cleaned = []
#     for a in arrays:
#         a = np.nan_to_num(a, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
#         cleaned.append(a)
#     return cleaned if len(cleaned) > 1 else cleaned[0]


# def get_emd_class():
#     """
#     Lazily import PyEMD.EMD from the *current* interpreter.

#     This avoids stale global state and ensures we use the active env.
#     """
#     try:
#         from PyEMD import EMD as _EMD
#         return _EMD
#     except Exception as e:
#         raise ImportError(
#             "PyEMD appears to be unavailable in this Python interpreter.\n"
#             "Make sure you are running inside the environment where you "
#             "installed it (e.g. tflow_2.12) and that `pip show PyEMD` works.\n"
#             f"Original import error: {e}"
#         )


# def decompose_window(
#     signal_1d: np.ndarray,
#     emd,
#     max_imfs: int | None = None,
# ) -> Tuple[np.ndarray, np.ndarray]:
#     """
#     Decompose one window with EMD and split into linear / nonlinear parts.

#     signal_1d: shape (T,)
#     returns:
#         linear:   (T,)
#         nonlinear:(T,)
#     """
#     x = np.asarray(signal_1d, dtype=np.float64)

#     # Different PyEMD versions expose either emd() or __call__
#     if hasattr(emd, "emd"):
#         imfs = emd.emd(x)
#     else:
#         imfs = emd(x)

#     # Fallback: if something odd happens, treat whole signal as "linear".
#     if not isinstance(imfs, np.ndarray) or imfs.ndim != 2 or imfs.shape[1] != x.shape[0]:
#         linear = x
#     else:
#         if max_imfs is not None and imfs.shape[0] > max_imfs:
#             imfs = imfs[:max_imfs]
#         # Last IMF is lowest-frequency / trend component
#         trend = imfs[-1]
#         linear = trend

#     nonlinear = x - linear
#     return linear.astype(np.float32), nonlinear.astype(np.float32)


# def build_emd_components(
#     X_load: np.ndarray,
#     max_imfs: int | None = None,
#     verbose: bool = True,
# ) -> Tuple[np.ndarray, np.ndarray]:
#     """
#     Apply EMD window-wise on (N, T) aggregate load matrix.

#     Returns:
#         linear_seq:   (N, T, 1)
#         nonlinear_seq:(N, T, 1)
#     """
#     EMD_cls = get_emd_class()
#     emd = EMD_cls()

#     N, T = X_load.shape
#     linear_seq = np.zeros((N, T, 1), dtype=np.float32)
#     nonlinear_seq = np.zeros((N, T, 1), dtype=np.float32)

#     for i in range(N):
#         lin, nonlin = decompose_window(X_load[i], emd=emd, max_imfs=max_imfs)
#         if lin.shape[0] != T or nonlin.shape[0] != T:
#             # Safety fallback: pure copy of input
#             lin = X_load[i].astype(np.float32)
#             nonlin = (X_load[i] - lin).astype(np.float32)

#         linear_seq[i, :, 0] = lin
#         nonlinear_seq[i, :, 0] = nonlin

#         if verbose and (i + 1) % 500 == 0:
#             print(f"[EMD] processed {i + 1}/{N} windows")

#     return linear_seq, nonlinear_seq


# def build_gru_branch(
#     T: int,
#     input_dim: int,
#     K: int,
#     units: int = 32,
#     dropout: float = 0.2,
#     name: str = "gru_branch",
# ) -> keras.Model:
#     """
#     Simple GRU-based forecaster for one sequence input.
#       Input:  (T, input_dim)
#       Output: (K,)
#     """
#     inp = keras.Input(shape=(T, input_dim), name=f"{name}_input")
#     x = layers.GRU(units, return_sequences=False, name=f"{name}_gru")(inp)
#     if dropout > 0.0:
#         x = layers.Dropout(dropout, name=f"{name}_dropout")(x)
#     out = layers.Dense(K, activation="linear", name=f"{name}_dense")(x)

#     model = keras.Model(inputs=inp, outputs=out, name=name)
#     opt = keras.optimizers.Adam(learning_rate=1e-3, clipnorm=1.0)
#     model.compile(optimizer=opt, loss="mse")
#     return model


# def fit_branch(
#     model: keras.Model,
#     X_train: np.ndarray,
#     Y_train: np.ndarray,
#     X_val: np.ndarray,
#     Y_val: np.ndarray,
#     epochs: int,
#     batch_size: int,
#     patience: int,
#     ckpt_path: str | None = None,
# ):
#     es = keras.callbacks.EarlyStopping(
#         monitor="val_loss", patience=patience, restore_best_weights=True, verbose=1
#     )
#     callbacks = [es]
#     if ckpt_path is not None:
#         mc = keras.callbacks.ModelCheckpoint(
#             ckpt_path,
#             monitor="val_loss",
#             save_best_only=True,
#             save_weights_only=True,
#             verbose=1,
#         )
#         callbacks.append(mc)

#     model.fit(
#         X_train,
#         Y_train,
#         validation_data=(X_val, Y_val),
#         epochs=epochs,
#         batch_size=batch_size,
#         callbacks=callbacks,
#         verbose=2,
#     )
#     return model


# def train_meta_linear_stack(
#     base_val_preds: np.ndarray,  # (N_val, M, K)
#     base_test_preds: np.ndarray | None,  # (N_test, M, K) or None
#     Y_val: np.ndarray,  # (N_val, K) or (K, N_val)
# ):
#     """
#     Train a horizon-wise linear regression stacker.

#     Returns:
#         Y_pred: (N_test, K) if base_test_preds is not None,
#                 otherwise (N_val, K),
#         weights: (K, M+1)
#     """
#     base_val_preds = np.nan_to_num(base_val_preds)
#     Y_val = np.nan_to_num(np.asarray(Y_val))

#     N_val, M, K = base_val_preds.shape

#     # Ensure Y_val has shape (N_val, K)
#     if Y_val.ndim == 1:
#         Y_val = Y_val[:, None]

#     if Y_val.shape[0] != N_val and Y_val.shape[1] == N_val:
#         # Looks like (K, N_val) -> transpose
#         Y_val = Y_val.T

#     if Y_val.shape[0] != N_val:
#         raise ValueError(
#             f"Y_val first dimension must be N_val={N_val}, got {Y_val.shape}"
#         )
#     if Y_val.shape[1] != K:
#         raise ValueError(
#             f"Y_val second dimension must be K={K}, got {Y_val.shape}"
#         )

#     lambda_reg = 1e-6
#     weights = np.zeros((K, M + 1), dtype=np.float32)

#     if base_test_preds is not None:
#         base_test_preds = np.nan_to_num(base_test_preds)
#         N_test = base_test_preds.shape[0]
#         Y_pred = np.zeros((N_test, K), dtype=np.float32)
#     else:
#         base_test_preds = base_val_preds
#         N_test = N_val
#         Y_pred = np.zeros((N_val, K), dtype=np.float32)

#     for k in range(K):
#         Xk = base_val_preds[:, :, k]  # (N_val, M)
#         yk = Y_val[:, k]              # (N_val,)

#         # Add bias term
#         Xk_aug = np.concatenate(
#             [Xk, np.ones((N_val, 1), dtype=Xk.dtype)], axis=1
#         )  # (N_val, M+1)

#         A = Xk_aug.T @ Xk_aug + lambda_reg * np.eye(M + 1, dtype=Xk.dtype)
#         b = Xk_aug.T @ yk                  # (M+1,)
#         w = np.linalg.solve(A, b)         # (M+1,)

#         weights[k, :] = w.astype(np.float32)

#         Xk_test = base_test_preds[:, :, k]  # (N_test, M)
#         Xk_test_aug = np.concatenate(
#             [Xk_test, np.ones((N_test, 1), dtype=Xk_test.dtype)], axis=1
#         )
#         Y_pred[:, k] = (Xk_test_aug @ w).astype(np.float32)

#     return Y_pred, weights


# # ----------------------------------------------------------------------
# # Main
# # ----------------------------------------------------------------------


# def main():
#     parser = argparse.ArgumentParser(
#         description="EMD-based stacked ensemble (linear + nonlinear + optional global) "
#         "for electric load forecasting."
#     )
#     parser.add_argument(
#         "--data_dir",
#         type=str,
#         default="./data",
#         help="Path to folder containing numpy data and scaling_stats.json",
#     )
#     parser.add_argument(
#         "--results_dir",
#         type=str,
#         default="./Results/EMD_Stack_Ensemble",
#         help="Where to save model and test outputs",
#     )
#     parser.add_argument(
#         "--max_imfs",
#         type=int,
#         default=None,
#         help="Maximum number of IMFs to retain from EMD (None = all).",
#     )
#     parser.add_argument(
#         "--linear_units",
#         type=int,
#         default=32,
#         help="Initial GRU units for linear (trend) branch.",
#     )
#     parser.add_argument(
#         "--nonlinear_units",
#         type=int,
#         default=32,
#         help="Initial GRU units for nonlinear branch.",
#     )
#     parser.add_argument(
#         "--global_units",
#         type=int,
#         default=32,
#         help="Initial GRU units for optional global (raw load) branch.",
#     )
#     parser.add_argument(
#         "--dropout",
#         type=float,
#         default=0.2,
#         help="Initial dropout rate.",
#     )
#     parser.add_argument(
#         "--batch_size",
#         type=int,
#         default=64,
#         help="Mini-batch size (fixed during search and final training).",
#     )
#     parser.add_argument(
#         "--epochs",
#         type=int,
#         default=500,
#         help="Maximum training epochs per branch for the final model.",
#     )
#     parser.add_argument(
#         "--patience",
#         type=int,
#         default=10,
#         help="Early stopping patience on val_loss for the final model.",
#     )
#     parser.add_argument(
#         "--use_global_branch",
#         action="store_true",
#         help="If set, include an additional GRU branch on raw aggregated load.",
#     )

#     args = parser.parse_args()

#     # reproducibility (best-effort)
#     np.random.seed(42)
#     tf.random.set_seed(42)

#     # -------- load dataset --------
#     print("[Data] loading dataset from", args.data_dir)
#     data = load_dataset(args.data_dir)
#     T = data["T"]
#     K = data["K"]

#     X_load_train = data["X_load_train"]  # (N_train, T)
#     X_load_val = data["X_load_val"]
#     X_load_test = data["X_load_test"]

#     Y_load_train = data["Y_load_train"]  # (N_train, K)
#     Y_load_val = data["Y_load_val"]
#     Y_load_test = data["Y_load_test"]

#     stats = data["scaling_stats"]
#     load_mean = float(stats["load"]["mean"])
#     load_std = float(np.sqrt(stats["load"]["var"]))

#     # Basic sanitization of raw sequences before EMD
#     X_load_train, X_load_val, X_load_test = sanitize_arrays(
#         X_load_train, X_load_val, X_load_test
#     )
#     Y_load_train, Y_load_val, Y_load_test = sanitize_arrays(
#         Y_load_train, Y_load_val, Y_load_test
#     )

#     # -------- EMD decomposition on aggregate load --------
#     print("[EMD] decomposing training windows")
#     L_train, NL_train = build_emd_components(
#         X_load_train, max_imfs=args.max_imfs, verbose=True
#     )
#     print("[EMD] decomposing validation windows")
#     L_val, NL_val = build_emd_components(
#         X_load_val, max_imfs=args.max_imfs, verbose=True
#     )
#     print("[EMD] decomposing test windows")
#     L_test, NL_test = build_emd_components(
#         X_load_test, max_imfs=args.max_imfs, verbose=True
#     )

#     # sanitize EMD outputs (and re-sanitize loads just in case)
#     (
#         L_train,
#         NL_train,
#         L_val,
#         NL_val,
#         L_test,
#         NL_test,
#         X_load_train,
#         X_load_val,
#         X_load_test,
#     ) = sanitize_arrays(
#         L_train,
#         NL_train,
#         L_val,
#         NL_val,
#         L_test,
#         NL_test,
#         X_load_train,
#         X_load_val,
#         X_load_test,
#     )

#     if args.use_global_branch:
#         X_train_seq = X_load_train[:, :, None].astype(np.float32)
#         X_val_seq = X_load_val[:, :, None].astype(np.float32)
#         X_test_seq = X_load_test[:, :, None].astype(np.float32)
#     else:
#         X_train_seq = X_val_seq = X_test_seq = None

#     results_dir = args.results_dir
#     os.makedirs(results_dir, exist_ok=True)

#     # Save a small config for bookkeeping (raw settings)
#     cfg_path = os.path.join(results_dir, "config_emd_stack_raw.json")
#     with open(cfg_path, "w") as f:
#         json.dump(
#             {
#                 "T": int(T),
#                 "K": int(K),
#                 "max_imfs": args.max_imfs,
#                 "linear_units_init": args.linear_units,
#                 "nonlinear_units_init": args.nonlinear_units,
#                 "global_units_init": args.global_units,
#                 "dropout_init": args.dropout,
#                 "batch_size_init": args.batch_size,
#                 "epochs_final": args.epochs,
#                 "patience_final": args.patience,
#                 "use_global_branch": bool(args.use_global_branch),
#             },
#             f,
#             indent=2,
#         )

#     # ------------------------------------------------------------------
#     # Stage 1: hyperparameter search (10 epochs, patience=3)
#     # ------------------------------------------------------------------
#     print("[HParam] Starting hyperparameter search (10 epochs, patience=3)")

#     search_epochs = 10
#     search_patience = 3

#     # Architectural search: separate widths per branch, plus dropout.
#     linear_units_candidates = [32, 64, 128]
#     nonlinear_units_candidates = [32, 64, 128]
#     dropout_candidates = [0.1, 0.3]

#     if args.use_global_branch:
#         global_units_candidates = [32, 64, 128]
#     else:
#         global_units_candidates = [None]  # placeholder, not used

#     fixed_bs = args.batch_size  # e.g. 64

#     sensitivity = []
#     best_cfg = None
#     best_val_rmse_norm = np.inf

#     trial_idx = 0
#     for lin_u in linear_units_candidates:
#         for nonlin_u in nonlinear_units_candidates:
#             for glob_u in global_units_candidates:
#                 for dr in dropout_candidates:
#                     trial_idx += 1
#                     print(
#                         f"[HParam] Trial {trial_idx}: "
#                         f"linear_units={lin_u}, nonlinear_units={nonlin_u}, "
#                         f"global_units={glob_u}, dropout={dr}, "
#                         f"batch_size={fixed_bs}"
#                     )

#                     keras.backend.clear_session()

#                     # Linear branch
#                     linear_model = build_gru_branch(
#                         T=T,
#                         input_dim=1,
#                         K=K,
#                         units=lin_u,
#                         dropout=dr,
#                         name=f"linear_gru_trial{trial_idx}",
#                     )
#                     fit_branch(
#                         linear_model,
#                         L_train,
#                         Y_load_train,
#                         L_val,
#                         Y_load_val,
#                         epochs=search_epochs,
#                         batch_size=fixed_bs,
#                         patience=search_patience,
#                         ckpt_path=None,
#                     )

#                     # Nonlinear branch
#                     nonlinear_model = build_gru_branch(
#                         T=T,
#                         input_dim=1,
#                         K=K,
#                         units=nonlin_u,
#                         dropout=dr,
#                         name=f"nonlinear_gru_trial{trial_idx}",
#                     )
#                     fit_branch(
#                         nonlinear_model,
#                         NL_train,
#                         Y_load_train,
#                         NL_val,
#                         Y_load_val,
#                         epochs=search_epochs,
#                         batch_size=fixed_bs,
#                         patience=search_patience,
#                         ckpt_path=None,
#                     )

#                     branch_preds_val = []
#                     branch_preds_val.append(
#                         linear_model.predict(L_val, batch_size=fixed_bs, verbose=0)
#                     )
#                     branch_preds_val.append(
#                         nonlinear_model.predict(NL_val, batch_size=fixed_bs, verbose=0)
#                     )

#                     # Optional global branch
#                     if args.use_global_branch and X_train_seq is not None:
#                         global_model = build_gru_branch(
#                             T=T,
#                             input_dim=1,
#                             K=K,
#                             units=glob_u,
#                             dropout=dr,
#                             name=f"global_gru_trial{trial_idx}",
#                         )
#                         fit_branch(
#                             global_model,
#                             X_train_seq,
#                             Y_load_train,
#                             X_val_seq,
#                             Y_load_val,
#                             epochs=search_epochs,
#                             batch_size=fixed_bs,
#                             patience=search_patience,
#                             ckpt_path=None,
#                         )
#                         branch_preds_val.append(
#                             global_model.predict(X_val_seq, batch_size=fixed_bs, verbose=0)
#                         )

#                     # Stack across branches: list length M, each (N_val, K)
#                     # Shape: (N_val, M, K)
#                     base_val = np.stack(branch_preds_val, axis=1)

#                     # Train stacker on val and also predict on val (base_test=None)
#                     Y_val_pred_norm, _ = train_meta_linear_stack(
#                         base_val_preds=base_val,
#                         base_test_preds=None,
#                         Y_val=Y_load_val,
#                     )

#                     se = (Y_val_pred_norm - Y_load_val) ** 2
#                     mse_norm = float(np.mean(se))
#                     rmse_norm = float(np.sqrt(mse_norm))
#                     rmse_orig = float(rmse_norm * load_std)

#                     sensitivity.append(
#                         {
#                             "trial": trial_idx,
#                             "linear_units": int(lin_u),
#                             "nonlinear_units": int(nonlin_u),
#                             "global_units": int(glob_u) if glob_u is not None else None,
#                             "dropout": float(dr),
#                             "batch_size": int(fixed_bs),
#                             "val_mse_norm": mse_norm,
#                             "val_rmse_norm": rmse_norm,
#                             "val_rmse_orig": rmse_orig,
#                         }
#                     )

#                     print(
#                         f"[HParam] Trial {trial_idx} "
#                         f"val RMSE (norm)={rmse_norm:.6f}, RMSE (orig)={rmse_orig:.6f}"
#                     )

#                     if rmse_norm < best_val_rmse_norm:
#                         best_val_rmse_norm = rmse_norm
#                         best_cfg = {
#                             "linear_units": int(lin_u),
#                             "nonlinear_units": int(nonlin_u),
#                             "global_units": int(glob_u) if glob_u is not None else None,
#                             "dropout": float(dr),
#                             "batch_size": int(fixed_bs),
#                         }

#     # Save sensitivity and best hyperparameters
#     sensitivity_path = os.path.join(results_dir, "hparam_sensitivity.json")
#     with open(sensitivity_path, "w") as f:
#         json.dump(sensitivity, f, indent=2)

#     best_cfg_path = os.path.join(results_dir, "best_hparams.json")
#     with open(best_cfg_path, "w") as f:
#         json.dump(best_cfg, f, indent=2)

#     print("[HParam] Best hyperparameters:", best_cfg)
#     print("[HParam] Best val RMSE (norm):", best_val_rmse_norm)

#     # ------------------------------------------------------------------
#     # Stage 2: final training with best hyperparameters
#     #         (up to 500 epochs, patience=10 by default)
#     # ------------------------------------------------------------------
#     keras.backend.clear_session()

#     final_epochs = args.epochs        # default 500
#     final_patience = args.patience    # default 10
#     final_batch_size = int(best_cfg["batch_size"])
#     linear_units_best = int(best_cfg["linear_units"])
#     nonlinear_units_best = int(best_cfg["nonlinear_units"])
#     if best_cfg["global_units"] is not None:
#         global_units_best = int(best_cfg["global_units"])
#     else:
#         global_units_best = int(args.global_units)

#     print(
#         f"[Final] Training ensemble with best hyperparameters: "
#         f"linear_units={linear_units_best}, "
#         f"nonlinear_units={nonlinear_units_best}, "
#         f"global_units={global_units_best if args.use_global_branch else 'N/A'}, "
#         f"dropout={best_cfg['dropout']}, "
#         f"batch_size={final_batch_size}, epochs={final_epochs}, "
#         f"patience={final_patience}"
#     )

#     branch_preds_val = []
#     branch_preds_test = []

#     # Linear (trend) branch
#     print("[Model] training linear GRU branch on EMD trend component (final)")
#     linear_model = build_gru_branch(
#         T=T,
#         input_dim=1,
#         K=K,
#         units=linear_units_best,
#         dropout=float(best_cfg["dropout"]),
#         name="linear_gru",
#     )
#     linear_ckpt = os.path.join(results_dir, "linear_gru_best.h5")
#     fit_branch(
#         linear_model,
#         L_train,
#         Y_load_train,
#         L_val,
#         Y_load_val,
#         epochs=final_epochs,
#         batch_size=final_batch_size,
#         patience=final_patience,
#         ckpt_path=linear_ckpt,
#     )
#     branch_preds_val.append(
#         linear_model.predict(L_val, batch_size=final_batch_size, verbose=0)
#     )
#     branch_preds_test.append(
#         linear_model.predict(L_test, batch_size=final_batch_size, verbose=0)
#     )

#     # Nonlinear branch
#     print("[Model] training nonlinear GRU branch on EMD residual component (final)")
#     nonlinear_model = build_gru_branch(
#         T=T,
#         input_dim=1,
#         K=K,
#         units=nonlinear_units_best,
#         dropout=float(best_cfg["dropout"]),
#         name="nonlinear_gru",
#     )
#     nonlinear_ckpt = os.path.join(results_dir, "nonlinear_gru_best.h5")
#     fit_branch(
#         nonlinear_model,
#         NL_train,
#         Y_load_train,
#         NL_val,
#         Y_load_val,
#         epochs=final_epochs,
#         batch_size=final_batch_size,
#         patience=final_patience,
#         ckpt_path=nonlinear_ckpt,
#     )
#     branch_preds_val.append(
#         nonlinear_model.predict(NL_val, batch_size=final_batch_size, verbose=0)
#     )
#     branch_preds_test.append(
#         nonlinear_model.predict(NL_test, batch_size=final_batch_size, verbose=0)
#     )

#     # Optional global branch on raw windows (approximates TL/global model)
#     if args.use_global_branch and X_train_seq is not None:
#         print("[Model] training global GRU branch on raw aggregated load (final)")
#         global_model = build_gru_branch(
#             T=T,
#             input_dim=1,
#             K=K,
#             units=global_units_best,
#             dropout=float(best_cfg["dropout"]),
#             name="global_gru",
#         )
#         global_ckpt = os.path.join(results_dir, "global_gru_best.h5")
#         fit_branch(
#             global_model,
#             X_train_seq,
#             Y_load_train,
#             X_val_seq,
#             Y_load_val,
#             epochs=final_epochs,
#             batch_size=final_batch_size,
#             patience=final_patience,
#             ckpt_path=global_ckpt,
#         )
#         branch_preds_val.append(
#             global_model.predict(X_val_seq, batch_size=final_batch_size, verbose=0)
#         )
#         branch_preds_test.append(
#             global_model.predict(X_test_seq, batch_size=final_batch_size, verbose=0)
#         )

#     # Stack branch predictions: list length = M, each (N_val, K)/(N_test, K)
#     # Shape: (N_val, M, K) and (N_test, M, K)
#     base_val = np.stack(branch_preds_val, axis=1)
#     base_test = np.stack(branch_preds_test, axis=1)

#     print("[Stack] training linear meta-model on validation predictions (final)")
#     Y_pred_test_norm, meta_weights = train_meta_linear_stack(
#         base_val_preds=base_val,
#         base_test_preds=base_test,
#         Y_val=Y_load_val,
#     )

#     # Optionally save meta weights
#     np.save(os.path.join(results_dir, "meta_weights.npy"), meta_weights)

#     # -------- denormalization and saving --------
#     Y_true_test_norm = Y_load_test
#     Y_pred_test = Y_pred_test_norm * load_std + load_mean
#     Y_true_test = Y_true_test_norm * load_std + load_mean

#     np.save(os.path.join(results_dir, "Y_true_test.npy"), Y_true_test)
#     np.save(os.path.join(results_dir, "Y_pred_test.npy"), Y_pred_test)

#     print("[Done] Saved:")
#     print("   ", os.path.join(results_dir, "Y_true_test.npy"))
#     print("   ", os.path.join(results_dir, "Y_pred_test.npy"))
#     print("   ", sensitivity_path)
#     print("   ", best_cfg_path)


# if __name__ == "__main__":
#     main()


# src/train_emd_stack_ensemble.py

import os
import argparse
import json
from typing import Tuple, Optional, Dict, Any

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

from src.data_loader import load_dataset

# ----------------------------------------------------------------------
# Optional Optuna
# ----------------------------------------------------------------------
try:
    import optuna
    OPTUNA_AVAILABLE = True
except Exception:
    OPTUNA_AVAILABLE = False


# ----------------------------------------------------------------------
# Utils
# ----------------------------------------------------------------------
def sanitize_arrays(*arrays):
    """Replace NaN/±inf with 0 and cast to float32."""
    cleaned = []
    for a in arrays:
        a = np.nan_to_num(a, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        cleaned.append(a)
    return cleaned if len(cleaned) > 1 else cleaned[0]


def get_emd_class():
    """
    Lazily import PyEMD.EMD from the current interpreter.
    """
    try:
        from PyEMD import EMD as _EMD
        return _EMD
    except Exception as e:
        raise ImportError(
            "PyEMD appears to be unavailable in this Python interpreter.\n"
            "Make sure you are running inside the environment where you "
            "installed it (e.g. tflow_2.12) and that `pip show PyEMD` works.\n"
            f"Original import error: {e}"
        )


def decompose_window(
    signal_1d: np.ndarray,
    emd,
    max_imfs: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Decompose one window with EMD and split into linear / nonlinear parts.

    signal_1d: shape (T,)
    returns:
        linear:    (T,)
        nonlinear: (T,)
    """
    x = np.asarray(signal_1d, dtype=np.float64)

    if hasattr(emd, "emd"):
        imfs = emd.emd(x)
    else:
        imfs = emd(x)

    if not isinstance(imfs, np.ndarray) or imfs.ndim != 2 or imfs.shape[1] != x.shape[0]:
        linear = x
    else:
        if max_imfs is not None and imfs.shape[0] > max_imfs:
            imfs = imfs[:max_imfs]
        linear = imfs[-1]  # lowest-frequency / trend-like IMF

    nonlinear = x - linear
    return linear.astype(np.float32), nonlinear.astype(np.float32)


def build_emd_components(
    X_load: np.ndarray,
    max_imfs: Optional[int] = None,
    verbose: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Apply EMD window-wise on (N, T) aggregate load matrix.

    Returns:
        linear_seq:    (N, T, 1)
        nonlinear_seq: (N, T, 1)
    """
    EMD_cls = get_emd_class()
    emd = EMD_cls()

    N, T = X_load.shape
    linear_seq = np.zeros((N, T, 1), dtype=np.float32)
    nonlinear_seq = np.zeros((N, T, 1), dtype=np.float32)

    for i in range(N):
        lin, nonlin = decompose_window(X_load[i], emd=emd, max_imfs=max_imfs)
        if lin.shape[0] != T or nonlin.shape[0] != T:
            lin = X_load[i].astype(np.float32)
            nonlin = (X_load[i] - lin).astype(np.float32)

        linear_seq[i, :, 0] = lin
        nonlinear_seq[i, :, 0] = nonlin

        if verbose and (i + 1) % 500 == 0:
            print(f"[EMD] processed {i + 1}/{N} windows")

    return linear_seq, nonlinear_seq


# ----------------------------------------------------------------------
# Base learners
# ----------------------------------------------------------------------
def build_gru_branch(
    T: int,
    input_dim: int,
    K: int,
    units: int = 32,
    dropout: float = 0.2,
    learning_rate: float = 1e-3,
    name: str = "gru_branch",
) -> keras.Model:
    """
    GRU forecaster for one sequence input.
      Input:  (T, input_dim)
      Output: (K,)
    """
    inp = keras.Input(shape=(T, input_dim), name=f"{name}_input")
    x = layers.GRU(units, return_sequences=False, name=f"{name}_gru")(inp)
    if dropout > 0.0:
        x = layers.Dropout(dropout, name=f"{name}_dropout")(x)
    out = layers.Dense(K, activation="linear", name=f"{name}_dense")(x)

    model = keras.Model(inputs=inp, outputs=out, name=name)
    opt = keras.optimizers.Adam(learning_rate=learning_rate, clipnorm=1.0)
    model.compile(optimizer=opt, loss="mse")
    return model


def build_tft_branch(
    T: int,
    input_dim: int,
    K: int,
    hidden_dim: int = 64,
    num_heads: int = 4,
    dropout: float = 0.1,
    learning_rate: float = 1e-3,
    name: str = "tft_branch",
) -> keras.Model:
    """
    Lightweight TFT-inspired model for univariate / low-dimensional inputs.

    This is not a full multi-input TFT with static covariates and
    variable-selection networks, but preserves the core idea:
    sequence encoding + self-attention + gated residual-style refinement.
    """
    inp = keras.Input(shape=(T, input_dim), name=f"{name}_input")

    # Temporal encoding
    x = layers.Dense(hidden_dim, activation="linear", name=f"{name}_proj")(inp)
    x = layers.LayerNormalization(name=f"{name}_proj_ln")(x)

    # Recurrent context (helps with small data)
    x = layers.GRU(hidden_dim, return_sequences=True, name=f"{name}_gru_ctx")(x)

    # Self-attention
    attn = layers.MultiHeadAttention(
        num_heads=num_heads,
        key_dim=max(1, hidden_dim // max(1, num_heads)),
        dropout=dropout,
        name=f"{name}_mha",
    )(x, x)

    x = layers.Add(name=f"{name}_attn_res")([x, attn])
    x = layers.LayerNormalization(name=f"{name}_attn_ln")(x)

    # Position-wise feed-forward
    ff = layers.Dense(hidden_dim * 2, activation="relu", name=f"{name}_ff1")(x)
    ff = layers.Dropout(dropout, name=f"{name}_ff_do")(ff)
    ff = layers.Dense(hidden_dim, activation="linear", name=f"{name}_ff2")(ff)

    x = layers.Add(name=f"{name}_ff_res")([x, ff])
    x = layers.LayerNormalization(name=f"{name}_ff_ln")(x)

    # Pooling to horizon head
    x = layers.GlobalAveragePooling1D(name=f"{name}_gap")(x)
    x = layers.Dropout(dropout, name=f"{name}_head_do")(x)
    out = layers.Dense(K, activation="linear", name=f"{name}_dense")(x)

    model = keras.Model(inputs=inp, outputs=out, name=name)
    opt = keras.optimizers.Adam(learning_rate=learning_rate, clipnorm=1.0)
    model.compile(optimizer=opt, loss="mse")
    return model


def fit_branch(
    model: keras.Model,
    X_train: np.ndarray,
    Y_train: np.ndarray,
    X_val: np.ndarray,
    Y_val: np.ndarray,
    epochs: int,
    batch_size: int,
    patience: int,
    ckpt_path: Optional[str] = None,
):
    es = keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=patience, restore_best_weights=True, verbose=1
    )
    callbacks = [es]

    if ckpt_path is not None:
        mc = keras.callbacks.ModelCheckpoint(
            ckpt_path,
            monitor="val_loss",
            save_best_only=True,
            save_weights_only=True,
            verbose=1,
        )
        callbacks.append(mc)

    model.fit(
        X_train,
        Y_train,
        validation_data=(X_val, Y_val),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callbacks,
        verbose=2,
    )
    return model


# ----------------------------------------------------------------------
# Stacking meta-model (linear regression, horizon-wise)
# ----------------------------------------------------------------------
def train_meta_linear_stack(
    base_val_preds: np.ndarray,          # (N_val, M, K)
    base_test_preds: Optional[np.ndarray],  # (N_test, M, K) or None
    Y_val: np.ndarray,                   # (N_val, K) or transposed
):
    """
    Train a horizon-wise linear regression stacker.

    Returns:
        Y_pred:  (N_test, K) if base_test_preds is not None else (N_val, K)
        weights: (K, M+1)  (last column is bias)
    """
    base_val_preds = np.nan_to_num(base_val_preds)
    Y_val = np.nan_to_num(np.asarray(Y_val))

    N_val, M, K = base_val_preds.shape

    if Y_val.ndim == 1:
        Y_val = Y_val[:, None]

    if Y_val.shape[0] != N_val and Y_val.shape[1] == N_val:
        Y_val = Y_val.T

    if Y_val.shape[0] != N_val:
        raise ValueError(f"Y_val first dimension must be N_val={N_val}, got {Y_val.shape}")
    if Y_val.shape[1] != K:
        raise ValueError(f"Y_val second dimension must be K={K}, got {Y_val.shape}")

    lambda_reg = 1e-6
    weights = np.zeros((K, M + 1), dtype=np.float32)

    if base_test_preds is not None:
        base_test_preds = np.nan_to_num(base_test_preds)
        N_test = base_test_preds.shape[0]
        Y_pred = np.zeros((N_test, K), dtype=np.float32)
    else:
        base_test_preds = base_val_preds
        N_test = N_val
        Y_pred = np.zeros((N_val, K), dtype=np.float32)

    for k in range(K):
        Xk = base_val_preds[:, :, k]  # (N_val, M)
        yk = Y_val[:, k]

        Xk_aug = np.concatenate([Xk, np.ones((N_val, 1), dtype=Xk.dtype)], axis=1)

        A = Xk_aug.T @ Xk_aug + lambda_reg * np.eye(M + 1, dtype=Xk.dtype)
        b = Xk_aug.T @ yk
        w = np.linalg.solve(A, b)

        weights[k, :] = w.astype(np.float32)

        Xk_test = base_test_preds[:, :, k]
        Xk_test_aug = np.concatenate([Xk_test, np.ones((N_test, 1), dtype=Xk_test.dtype)], axis=1)
        Y_pred[:, k] = (Xk_test_aug @ w).astype(np.float32)

    return Y_pred, weights


# ----------------------------------------------------------------------
# Hyperparameter search
# ----------------------------------------------------------------------
def optuna_search(
    T: int,
    K: int,
    L_train: np.ndarray,
    NL_train: np.ndarray,
    L_val: np.ndarray,
    NL_val: np.ndarray,
    Y_train: np.ndarray,
    Y_val: np.ndarray,
    load_std: float,
    n_trials: int,
    batch_size: int,
    search_epochs: int,
    search_patience: int,
) -> Dict[str, Any]:
    """
    Optimize a simplified EMD + GRU(linear) + TFT(nonlinear) + linear stacker.
    Objective: minimize val RMSE in normalized space after stacking.
    """

    def objective(trial: "optuna.Trial"):
        keras.backend.clear_session()

        # GRU (linear) search space
        lin_units = trial.suggest_categorical("linear_units", [16, 32, 64, 128])
        lin_dropout = trial.suggest_float("linear_dropout", 0.0, 0.3)
        lin_lr = trial.suggest_float("linear_lr", 1e-4, 3e-3, log=True)

        # TFT (nonlinear) search space
        tft_hidden = trial.suggest_categorical("tft_hidden_dim", [32, 64, 96, 128])
        tft_heads = trial.suggest_categorical("tft_num_heads", [2, 4, 8])
        tft_dropout = trial.suggest_float("tft_dropout", 0.05, 0.3)
        tft_lr = trial.suggest_float("tft_lr", 1e-4, 3e-3, log=True)

        # Build models
        linear_model = build_gru_branch(
            T=T, input_dim=1, K=K,
            units=lin_units, dropout=lin_dropout,
            learning_rate=lin_lr,
            name="linear_gru_opt"
        )
        nonlinear_model = build_tft_branch(
            T=T, input_dim=1, K=K,
            hidden_dim=tft_hidden, num_heads=tft_heads,
            dropout=tft_dropout, learning_rate=tft_lr,
            name="nonlinear_tft_opt"
        )

        # Train quickly
        fit_branch(
            linear_model, L_train, Y_train, L_val, Y_val,
            epochs=search_epochs, batch_size=batch_size, patience=search_patience
        )
        fit_branch(
            nonlinear_model, NL_train, Y_train, NL_val, Y_val,
            epochs=search_epochs, batch_size=batch_size, patience=search_patience
        )

        # Base predictions on val
        p_lin = linear_model.predict(L_val, batch_size=batch_size, verbose=0)
        p_nl = nonlinear_model.predict(NL_val, batch_size=batch_size, verbose=0)

        base_val = np.stack([p_lin, p_nl], axis=1)  # (N_val, 2, K)

        # Train stacker on val and predict val
        Y_val_pred_norm, _ = train_meta_linear_stack(base_val, None, Y_val)

        rmse_norm = float(np.sqrt(np.mean((Y_val_pred_norm - Y_val) ** 2)))
        # Report both spaces for logging visibility
        trial.set_user_attr("val_rmse_orig", float(rmse_norm * load_std))
        return rmse_norm

    sampler = optuna.samplers.TPESampler(seed=42)
    study = optuna.create_study(direction="minimize", sampler=sampler)
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

    best = study.best_params
    best["val_rmse_norm"] = float(study.best_value)
    best["val_rmse_orig"] = float(study.best_trial.user_attrs.get("val_rmse_orig", np.nan))
    return best


def grid_search_fallback(
    T: int,
    K: int,
    L_train: np.ndarray,
    NL_train: np.ndarray,
    L_val: np.ndarray,
    NL_val: np.ndarray,
    Y_train: np.ndarray,
    Y_val: np.ndarray,
    load_std: float,
    batch_size: int,
    search_epochs: int,
    search_patience: int,
) -> Tuple[list, Dict[str, Any]]:
    """
    Simple deterministic fallback search if Optuna is not available.
    """
    linear_units_candidates = [32, 64, 128]
    tft_hidden_candidates = [32, 64, 128]
    tft_heads_candidates = [2, 4]
    dropout_candidates = [0.1, 0.2, 0.3]

    sensitivity = []
    best_cfg = None
    best_val_rmse_norm = np.inf
    trial_idx = 0

    for lin_u in linear_units_candidates:
        for tft_h in tft_hidden_candidates:
            for tft_heads in tft_heads_candidates:
                for dr in dropout_candidates:
                    trial_idx += 1
                    print(
                        f"[HParam-FB] Trial {trial_idx}: "
                        f"linear_units={lin_u}, "
                        f"tft_hidden_dim={tft_h}, tft_heads={tft_heads}, "
                        f"dropout={dr}, batch_size={batch_size}"
                    )

                    keras.backend.clear_session()

                    linear_model = build_gru_branch(
                        T=T, input_dim=1, K=K,
                        units=lin_u, dropout=dr,
                        learning_rate=1e-3,
                        name=f"linear_gru_trial{trial_idx}"
                    )
                    nonlinear_model = build_tft_branch(
                        T=T, input_dim=1, K=K,
                        hidden_dim=tft_h, num_heads=tft_heads,
                        dropout=dr, learning_rate=1e-3,
                        name=f"nonlinear_tft_trial{trial_idx}"
                    )

                    fit_branch(
                        linear_model, L_train, Y_train, L_val, Y_val,
                        epochs=search_epochs, batch_size=batch_size, patience=search_patience
                    )
                    fit_branch(
                        nonlinear_model, NL_train, Y_train, NL_val, Y_val,
                        epochs=search_epochs, batch_size=batch_size, patience=search_patience
                    )

                    p_lin = linear_model.predict(L_val, batch_size=batch_size, verbose=0)
                    p_nl = nonlinear_model.predict(NL_val, batch_size=batch_size, verbose=0)

                    base_val = np.stack([p_lin, p_nl], axis=1)
                    Y_val_pred_norm, _ = train_meta_linear_stack(base_val, None, Y_val)

                    rmse_norm = float(np.sqrt(np.mean((Y_val_pred_norm - Y_val) ** 2)))
                    rmse_orig = float(rmse_norm * load_std)

                    sensitivity.append(
                        {
                            "trial": trial_idx,
                            "linear_units": int(lin_u),
                            "tft_hidden_dim": int(tft_h),
                            "tft_num_heads": int(tft_heads),
                            "dropout": float(dr),
                            "batch_size": int(batch_size),
                            "val_rmse_norm": rmse_norm,
                            "val_rmse_orig": rmse_orig,
                        }
                    )

                    if rmse_norm < best_val_rmse_norm:
                        best_val_rmse_norm = rmse_norm
                        best_cfg = {
                            "linear_units": int(lin_u),
                            "linear_dropout": float(dr),
                            "linear_lr": 1e-3,
                            "tft_hidden_dim": int(tft_h),
                            "tft_num_heads": int(tft_heads),
                            "tft_dropout": float(dr),
                            "tft_lr": 1e-3,
                            "batch_size": int(batch_size),
                            "val_rmse_norm": rmse_norm,
                            "val_rmse_orig": rmse_orig,
                        }

    return sensitivity, best_cfg


# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="EMD + GRU(linear) + TFT(nonlinear) stacked ensemble for electric load forecasting."
    )
    parser.add_argument("--data_dir", type=str, default="./data")
    parser.add_argument("--results_dir", type=str, default="./Results/EMD_Stack_Ensemble")
    parser.add_argument("--max_imfs", type=int, default=None)

    # Search controls
    parser.add_argument("--use_optuna", action="store_true",
                        help="Use Optuna for hyperparameter search if available.")
    parser.add_argument("--n_trials", type=int, default=20,
                        help="Number of Optuna trials (ignored if Optuna not used).")
    parser.add_argument("--search_epochs", type=int, default=10,
                        help="Epochs per trial during search.")
    parser.add_argument("--search_patience", type=int, default=3,
                        help="Early stopping patience during search.")

    # Final training controls
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--patience", type=int, default=10)

    args = parser.parse_args()

    np.random.seed(42)
    tf.random.set_seed(42)

    print("[Data] loading dataset from", args.data_dir)
    data = load_dataset(args.data_dir)
    T = data["T"]
    K = data["K"]

    X_load_train = data["X_load_train"]
    X_load_val = data["X_load_val"]
    X_load_test = data["X_load_test"]

    Y_load_train = data["Y_load_train"]
    Y_load_val = data["Y_load_val"]
    Y_load_test = data["Y_load_test"]

    stats = data["scaling_stats"]
    load_mean = float(stats["load"]["mean"])
    load_std = float(np.sqrt(stats["load"]["var"]))

    X_load_train, X_load_val, X_load_test = sanitize_arrays(
        X_load_train, X_load_val, X_load_test
    )
    Y_load_train, Y_load_val, Y_load_test = sanitize_arrays(
        Y_load_train, Y_load_val, Y_load_test
    )

    # -------- EMD decomposition on aggregate load --------
    print("[EMD] decomposing training windows")
    L_train, NL_train = build_emd_components(X_load_train, max_imfs=args.max_imfs, verbose=True)
    print("[EMD] decomposing validation windows")
    L_val, NL_val = build_emd_components(X_load_val, max_imfs=args.max_imfs, verbose=True)
    print("[EMD] decomposing test windows")
    L_test, NL_test = build_emd_components(X_load_test, max_imfs=args.max_imfs, verbose=True)

    L_train, NL_train, L_val, NL_val, L_test, NL_test = sanitize_arrays(
        L_train, NL_train, L_val, NL_val, L_test, NL_test
    )

    results_dir = args.results_dir
    os.makedirs(results_dir, exist_ok=True)

    # Save raw config (bookkeeping)
    cfg_path = os.path.join(results_dir, "config_emd_gru_tft.json")
    with open(cfg_path, "w") as f:
        json.dump(
            {
                "T": int(T),
                "K": int(K),
                "max_imfs": args.max_imfs,
                "batch_size": int(args.batch_size),
                "search_epochs": int(args.search_epochs),
                "search_patience": int(args.search_patience),
                "use_optuna": bool(args.use_optuna),
                "n_trials": int(args.n_trials),
                "epochs_final": int(args.epochs),
                "patience_final": int(args.patience),
                "tft_note": "Lightweight TFT-inspired block for single-sequence input.",
            },
            f,
            indent=2,
        )

    # ------------------------------------------------------------------
    # Stage 1: Hyperparameter search
    # ------------------------------------------------------------------
    print("[HParam] Starting hyperparameter search for EMD + GRU + TFT")

    sensitivity = []
    best_cfg: Dict[str, Any]

    if args.use_optuna and OPTUNA_AVAILABLE:
        print("[HParam] Optuna is available. Running Optuna search...")
        best_cfg = optuna_search(
            T=T, K=K,
            L_train=L_train, NL_train=NL_train,
            L_val=L_val, NL_val=NL_val,
            Y_train=Y_load_train, Y_val=Y_load_val,
            load_std=load_std,
            n_trials=args.n_trials,
            batch_size=args.batch_size,
            search_epochs=args.search_epochs,
            search_patience=args.search_patience,
        )
        # For consistency with your old outputs
        sensitivity_path = os.path.join(results_dir, "hparam_sensitivity.json")
        with open(sensitivity_path, "w") as f:
            json.dump([{"optuna_best": best_cfg}], f, indent=2)
    else:
        if args.use_optuna and not OPTUNA_AVAILABLE:
            print("[HParam] Optuna requested but not installed. Falling back to grid search.")
        sensitivity, best_cfg = grid_search_fallback(
            T=T, K=K,
            L_train=L_train, NL_train=NL_train,
            L_val=L_val, NL_val=NL_val,
            Y_train=Y_load_train, Y_val=Y_load_val,
            load_std=load_std,
            batch_size=args.batch_size,
            search_epochs=args.search_epochs,
            search_patience=args.search_patience,
        )
        sensitivity_path = os.path.join(results_dir, "hparam_sensitivity.json")
        with open(sensitivity_path, "w") as f:
            json.dump(sensitivity, f, indent=2)

    best_cfg["batch_size"] = int(best_cfg.get("batch_size", args.batch_size))

    best_cfg_path = os.path.join(results_dir, "best_hparams.json")
    with open(best_cfg_path, "w") as f:
        json.dump(best_cfg, f, indent=2)

    print("[HParam] Best hyperparameters:", best_cfg)

    # ------------------------------------------------------------------
    # Stage 2: Final training with best hyperparameters
    # ------------------------------------------------------------------
    keras.backend.clear_session()

    final_bs = int(best_cfg["batch_size"])
    final_epochs = args.epochs
    final_patience = args.patience

    lin_units = int(best_cfg.get("linear_units", 32))
    lin_dropout = float(best_cfg.get("linear_dropout", 0.2))
    lin_lr = float(best_cfg.get("linear_lr", 1e-3))

    tft_hidden = int(best_cfg.get("tft_hidden_dim", 64))
    tft_heads = int(best_cfg.get("tft_num_heads", 4))
    tft_dropout = float(best_cfg.get("tft_dropout", 0.1))
    tft_lr = float(best_cfg.get("tft_lr", 1e-3))

    print(
        "[Final] Training with "
        f"linear_units={lin_units}, linear_dropout={lin_dropout}, linear_lr={lin_lr}, "
        f"tft_hidden={tft_hidden}, tft_heads={tft_heads}, tft_dropout={tft_dropout}, tft_lr={tft_lr}, "
        f"batch_size={final_bs}, epochs={final_epochs}, patience={final_patience}"
    )

    # Linear GRU on EMD trend
    print("[Model] training linear GRU branch on EMD linear component (final)")
    linear_model = build_gru_branch(
        T=T, input_dim=1, K=K,
        units=lin_units, dropout=lin_dropout,
        learning_rate=lin_lr,
        name="linear_gru"
    )
    linear_ckpt = os.path.join(results_dir, "linear_gru_best.h5")
    fit_branch(
        linear_model,
        L_train, Y_load_train,
        L_val, Y_load_val,
        epochs=final_epochs,
        batch_size=final_bs,
        patience=final_patience,
        ckpt_path=linear_ckpt,
    )

    # Nonlinear TFT on EMD residual
    print("[Model] training nonlinear TFT branch on EMD nonlinear component (final)")
    nonlinear_model = build_tft_branch(
        T=T, input_dim=1, K=K,
        hidden_dim=tft_hidden, num_heads=tft_heads,
        dropout=tft_dropout,
        learning_rate=tft_lr,
        name="nonlinear_tft"
    )
    nonlinear_ckpt = os.path.join(results_dir, "nonlinear_tft_best.h5")
    fit_branch(
        nonlinear_model,
        NL_train, Y_load_train,
        NL_val, Y_load_val,
        epochs=final_epochs,
        batch_size=final_bs,
        patience=final_patience,
        ckpt_path=nonlinear_ckpt,
    )

    # Base predictions
    p_lin_val = linear_model.predict(L_val, batch_size=final_bs, verbose=0)
    p_nl_val = nonlinear_model.predict(NL_val, batch_size=final_bs, verbose=0)
    p_lin_test = linear_model.predict(L_test, batch_size=final_bs, verbose=0)
    p_nl_test = nonlinear_model.predict(NL_test, batch_size=final_bs, verbose=0)

    base_val = np.stack([p_lin_val, p_nl_val], axis=1)    # (N_val, 2, K)
    base_test = np.stack([p_lin_test, p_nl_test], axis=1) # (N_test, 2, K)

    print("[Stack] training linear regression meta-model (final)")
    Y_pred_test_norm, meta_weights = train_meta_linear_stack(
        base_val_preds=base_val,
        base_test_preds=base_test,
        Y_val=Y_load_val,
    )

    np.save(os.path.join(results_dir, "meta_weights.npy"), meta_weights)

    # -------- denormalization and saving --------
    # Keep your original saving contract
    Y_true_test_norm = Y_load_test
    Y_pred_test = Y_pred_test_norm * load_std + load_mean
    Y_true_test = Y_true_test_norm * load_std + load_mean

    np.save(os.path.join(results_dir, "Y_true_test.npy"), Y_true_test)
    np.save(os.path.join(results_dir, "Y_pred_test.npy"), Y_pred_test)

    print("[Done] Saved:")
    print("   ", os.path.join(results_dir, "Y_true_test.npy"))
    print("   ", os.path.join(results_dir, "Y_pred_test.npy"))
    print("   ", sensitivity_path)
    print("   ", best_cfg_path)


if __name__ == "__main__":
    main()
