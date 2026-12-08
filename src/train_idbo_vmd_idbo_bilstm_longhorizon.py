import os
import json
import argparse
import math
import time
import numpy as np

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, regularizers

from src.data_loader import load_dataset

try:
    from vmdpy import VMD
except ImportError as e:
    raise ImportError("vmdpy is required. Install with `pip install vmdpy`.") from e

try:
    from scipy.signal import hilbert
except Exception:
    hilbert = None


# ------------------------- utils -------------------------

def sanitize_arrays(*arrays):
    cleaned = []
    for a in arrays:
        a = np.nan_to_num(a, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        cleaned.append(a)
    return cleaned if len(cleaned) > 1 else cleaned[0]


def bernoulli_map_init(pop_size, dim, beta=0.7, seed=42):
    rng = np.random.default_rng(seed)
    Z = rng.random((pop_size, dim))
    for _ in range(3):
        mask = Z <= (1 - beta)
        Z = np.where(mask, Z / (1 - beta), (Z - (1 - beta)) / beta)
    return Z


def clip_bounds(x, lb, ub):
    return np.minimum(np.maximum(x, lb), ub)


# ------------------------- IDBO -------------------------

class IDBO:
    def __init__(self, pop_size=30, iters=50, seed=42, verbose=0, log_every=1):
        self.pop_size = pop_size
        self.iters = iters
        self.seed = seed
        self.verbose = verbose
        self.log_every = max(1, int(log_every))
        self.rng = np.random.default_rng(seed)

    def optimize(self, fitness_fn, lb, ub, is_int_mask=None):
        lb = np.asarray(lb, dtype=np.float64)
        ub = np.asarray(ub, dtype=np.float64)
        dim = lb.size
        is_int_mask = np.zeros(dim, dtype=bool) if is_int_mask is None else is_int_mask

        Z = bernoulli_map_init(self.pop_size, dim, beta=0.7, seed=self.seed)
        X = lb + Z * (ub - lb)
        X_prev = X.copy()

        def eval_pop(Xcand):
            fits = np.zeros((Xcand.shape[0],), dtype=np.float64)
            for i in range(Xcand.shape[0]):
                x = Xcand[i].copy()
                x[is_int_mask] = np.rint(x[is_int_mask])
                x = clip_bounds(x, lb, ub)
                fits[i] = fitness_fn(x)
            return fits

        फिट = eval_pop(X)
        best_idx = int(np.argmin(फिट))
        worst_idx = int(np.argmax(फिट))
        x_best = X[best_idx].copy()
        x_worst = X[worst_idx].copy()
        f_best = float(फिट[best_idx])

        S = 0.5
        k_deflect = 0.1
        b_roll = 0.5

        t0 = time.time()

        for t in range(1, self.iters + 1):
            R = 1 - t / max(1, self.iters)

            Lb_star = np.maximum(x_best * (1 - R), lb)
            Ub_star = np.minimum(x_best * (1 + R), ub)

            Lbb = np.maximum(x_best * (1 - R), lb)
            Ubb = np.minimum(x_best * (1 + R), ub)

            k_spiral = 1
            r_dyn = np.exp(k_spiral * np.cos(np.pi * t / max(1, self.iters)))

            X_new = X.copy()

            for i in range(self.pop_size):
                p = self.rng.random()

                if p < 0.30:
                    obstructed = self.rng.random() < 0.20
                    if not obstructed:
                        alpha_sign = -1.0 if self.rng.random() < 0.5 else 1.0
                        delta_x = np.abs(X[i] - x_worst)
                        X_new[i] = X[i] + alpha_sign * k_deflect * X_prev[i] + b_roll * delta_x
                    else:
                        theta = self.rng.random() * np.pi
                        X_new[i] = X[i] + np.tan(theta) * np.abs(X[i] - X_prev[i])

                elif p < 0.55:
                    l = self.rng.uniform(-1, 1)
                    b1 = self.rng.random(dim)
                    b2 = self.rng.random(dim)
                    spiral = np.exp(r_dyn * l) * np.cos(2 * np.pi * l)
                    X_new[i] = (
                        x_best
                        + spiral * b1 * (X[i] - Lb_star)
                        + spiral * b2 * (X[i] - Ub_star)
                    )

                elif p < 0.85:
                    C1 = self.rng.normal(loc=0.0, scale=1.0)
                    C2 = self.rng.random(dim)
                    lam = np.exp(t / max(1, self.iters)) / np.e
                    X_new[i] = (
                        X[i]
                        + C1 * (X[i] - Lbb)
                        + C2 * (X[i] - Ubb)
                        + lam * (x_best - X[i])
                    )

                else:
                    g = self.rng.normal(size=dim)
                    X_new[i] = x_best + S * g * (np.abs(X[i] - x_best) + np.abs(X[i] - x_best))

                X_new[i] = clip_bounds(X_new[i], lb, ub)

            X_prev = X.copy()
            X = X_new

            फिट = eval_pop(X)
            best_idx = int(np.argmin(फिट))
            worst_idx = int(np.argmax(फिट))

            if float(फिट[best_idx]) < f_best:
                f_best = float(फिट[best_idx])
                x_best = X[best_idx].copy()

            x_worst = X[worst_idx].copy()

            if self.verbose and (t % self.log_every == 0 or t == 1 or t == self.iters):
                dt = time.time() - t0
                print(f"    [IDBO] iter {t:03d}/{self.iters}  best_f={f_best:.6f}  elapsed={dt:.1f}s")

        x_best[is_int_mask] = np.rint(x_best[is_int_mask])
        x_best = clip_bounds(x_best, lb, ub)
        return x_best, f_best


# ------------------------- VMD + envelope entropy objective -------------------------

def decompose_vmd(signal_1d, num_modes=6, alpha=2000.0, tau=0.0, dc=0, init=1, tol=1e-7):
    f = np.asarray(signal_1d, dtype=np.float64)
    u, _, _ = VMD(f, alpha, tau, int(num_modes), dc, init, tol)  # (K, L)
    return u.T.astype(np.float32)  # (L, K)


def envelope_entropy_1d(x):
    x = np.asarray(x, dtype=np.float64)
    if hilbert is None:
        env = np.abs(x)
    else:
        env = np.abs(hilbert(x))
    s = env.sum() + 1e-12
    p = env / s
    return float(-(p * np.log(p + 1e-12)).sum())


def vmd_avg_envelope_entropy(
    X_load, num_modes, alpha,
    sample_size=200, seed=123,
    tau=0.0, dc=0, init=1, tol=1e-7,
    downsample=1, progress_every=50
):
    rng = np.random.default_rng(seed)
    N = X_load.shape[0]
    idx = np.arange(N) if N <= sample_size else rng.choice(N, size=sample_size, replace=False)

    vals = []
    t0 = time.time()

    for j, i in enumerate(idx, start=1):
        sig = X_load[i]
        if downsample and downsample > 1:
            sig = sig[::downsample]

        modes = decompose_vmd(sig, num_modes=num_modes, alpha=alpha,
                              tau=tau, dc=dc, init=init, tol=tol)

        if modes.ndim != 2 or modes.shape[1] != int(num_modes):
            continue

        ep_m = [envelope_entropy_1d(modes[:, m]) for m in range(int(num_modes))]
        vals.append(np.mean(ep_m))

        if progress_every and (j % progress_every == 0 or j == len(idx)):
            dt = time.time() - t0
            print(f"        [Entropy] {j}/{len(idx)} windows  K={num_modes} alpha={alpha:.2f}  elapsed={dt:.1f}s")

    if len(vals) == 0:
        return 1e9
    return float(np.mean(vals))


# ------------------------- IMF dataset construction -------------------------

def build_imf_trainval_from_windows(
    X_load, Y_load, num_modes, alpha, tau, dc, init, tol,
    progress_every=200, max_windows=None
):
    N, T = X_load.shape
    K = Y_load.shape[1]

    if max_windows is not None:
        N = min(N, int(max_windows))
        X_load = X_load[:N]
        Y_load = Y_load[:N]

    X_modes = [np.zeros((N, T, 1), dtype=np.float32) for _ in range(num_modes)]
    Y_modes = [np.zeros((N, K), dtype=np.float32) for _ in range(num_modes)]

    t0 = time.time()
    for i in range(N):
        concat = np.concatenate([X_load[i], Y_load[i]], axis=0)
        modes = decompose_vmd(concat, num_modes, alpha, tau, dc, init, tol)
        if modes.shape != (T + K, num_modes):
            modes = np.zeros((T + K, num_modes), dtype=np.float32)

        for m in range(num_modes):
            X_modes[m][i, :, 0] = modes[:T, m]
            Y_modes[m][i, :] = modes[T:, m]

        if progress_every and ((i + 1) % progress_every == 0 or (i + 1) == N):
            dt = time.time() - t0
            print(f"    [VMD build] {i+1}/{N} windows  elapsed={dt:.1f}s")

    return X_modes, Y_modes


def build_imf_test_from_past(
    X_load, num_modes, alpha, tau, dc, init, tol,
    progress_every=200, max_windows=None
):
    N, T = X_load.shape

    if max_windows is not None:
        N = min(N, int(max_windows))
        X_load = X_load[:N]

    X_modes = [np.zeros((N, T, 1), dtype=np.float32) for _ in range(num_modes)]

    t0 = time.time()
    for i in range(N):
        modes = decompose_vmd(X_load[i], num_modes, alpha, tau, dc, init, tol)
        if modes.shape != (T, num_modes):
            modes = np.zeros((T, num_modes), dtype=np.float32)

        for m in range(num_modes):
            X_modes[m][i, :, 0] = modes[:, m]

        if progress_every and ((i + 1) % progress_every == 0 or (i + 1) == N):
            dt = time.time() - t0
            print(f"    [VMD test] {i+1}/{N} windows  elapsed={dt:.1f}s")

    return X_modes


# ------------------------- BiLSTM model -------------------------

def build_bilstm_imf_model(T, K, hidden_units=64, lr=1e-3, weight_decay=1e-6):
    reg = regularizers.l2(weight_decay) if weight_decay and weight_decay > 0 else None

    inp = keras.Input(shape=(T, 1), name="imf_seq")
    x = layers.Bidirectional(
        layers.LSTM(
            int(hidden_units),
            return_sequences=False,
            kernel_regularizer=reg,
            recurrent_regularizer=reg,
        )
    )(inp)
    out = layers.Dense(K, activation="linear", kernel_regularizer=reg)(x)

    model = keras.Model(inp, out, name="IDBO_IMF_BiLSTM")
    opt = keras.optimizers.Adam(learning_rate=float(lr), clipnorm=1.0)
    model.compile(optimizer=opt, loss="mse", metrics=["mse"])
    return model


def idbo_optimize_bilstm_hparams(X_tr, Y_tr, X_va, Y_va, T, K, pop=30, iters=50, seed=42, verbose=0):
    n_tr = X_tr.shape[0]
    n_va = X_va.shape[0]
    tr_small = max(1, int(0.05 * n_tr))
    va_small = max(1, int(0.20 * n_va))

    X_tr_s = X_tr[:tr_small]
    Y_tr_s = Y_tr[:tr_small]
    X_va_s = X_va[:va_small]
    Y_va_s = Y_va[:va_small]

    def fitness(xvec):
        lr, wd, hu = xvec.tolist()
        hu = int(np.clip(round(hu), 1, 100))
        lr = float(np.clip(lr, 1e-5, 1e-2))
        wd = float(np.clip(wd, 1e-6, 1e-2))

        model = build_bilstm_imf_model(T, K, hidden_units=hu, lr=lr, weight_decay=wd)
        es = keras.callbacks.EarlyStopping(monitor="val_loss", patience=5,
                                           restore_best_weights=True, verbose=0)

        model.fit(
            X_tr_s, Y_tr_s,
            validation_data=(X_va_s, Y_va_s),
            epochs=50,
            batch_size=16,
            callbacks=[es],
            verbose=0
        )

        val_loss, _ = model.evaluate(X_va_s, Y_va_s, verbose=0)
        if not np.isfinite(val_loss):
            return 1e9
        return float(val_loss)

    lb = [1e-5, 1e-6, 1]
    ub = [1e-2, 1e-2, 100]
    is_int = np.array([False, False, True])

    optimizer = IDBO(pop_size=pop, iters=iters, seed=seed, verbose=verbose, log_every=max(1, iters // 5))
    x_best, f_best = optimizer.optimize(fitness, lb, ub, is_int_mask=is_int)

    lr, wd, hu = x_best.tolist()
    return {
        "lr": float(lr),
        "weight_decay": float(wd),
        "hidden_units": int(hu),
        "batch_size": 16
    }, f_best


# ------------------------- main pipeline -------------------------

def main():
    parser = argparse.ArgumentParser(
        description="IDBO-VMD-IDBO-BiLSTM long-horizon pipeline with progress + speed knobs."
    )
    parser.add_argument("--data_dir", type=str, default="./data")
    parser.add_argument("--results_dir", type=str, default="../Results/IDBO_VMD_IDBO_BiLSTM")

    parser.add_argument("--vmd_tau", type=float, default=0.0)
    parser.add_argument("--vmd_dc", type=int, default=0)
    parser.add_argument("--vmd_init", type=int, default=1)
    parser.add_argument("--vmd_tol", type=float, default=1e-7)

    parser.add_argument("--vmd_alpha_min", type=float, default=10.0)
    parser.add_argument("--vmd_alpha_max", type=float, default=1000.0)
    parser.add_argument("--num_modes_min", type=int, default=1)
    parser.add_argument("--num_modes_max", type=int, default=8)

    parser.add_argument("--idbo_vmd_pop", type=int, default=30)
    parser.add_argument("--idbo_vmd_iters", type=int, default=50)
    parser.add_argument("--vmd_entropy_sample", type=int, default=200)
    parser.add_argument("--vmd_entropy_downsample", type=int, default=1)
    parser.add_argument("--vmd_entropy_progress_every", type=int, default=50)

    parser.add_argument("--idbo_bilstm_pop", type=int, default=30)
    parser.add_argument("--idbo_bilstm_iters", type=int, default=50)

    parser.add_argument("--epochs", type=int, default=300)

    parser.add_argument("--idbo_verbose", type=int, default=0)

    # Debug speed switch
    parser.add_argument("--fast_dev", type=int, default=0,
                        help="If 1, limits windows and epochs for quick pipeline check.")
    parser.add_argument("--max_windows_train", type=int, default=0)
    parser.add_argument("--max_windows_val", type=int, default=0)
    parser.add_argument("--max_windows_test", type=int, default=0)
    parser.add_argument("--vmd_build_progress_every", type=int, default=200)

    args = parser.parse_args()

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
    load_mean = stats["load"]["mean"]
    load_std = (stats["load"]["var"]) ** 0.5

    os.makedirs(args.results_dir, exist_ok=True)

    # fast_dev defaults
    if args.fast_dev:
        args.idbo_vmd_pop = min(args.idbo_vmd_pop, 6)
        args.idbo_vmd_iters = min(args.idbo_vmd_iters, 6)
        args.vmd_entropy_sample = min(args.vmd_entropy_sample, 10)
        args.idbo_bilstm_pop = min(args.idbo_bilstm_pop, 6)
        args.idbo_bilstm_iters = min(args.idbo_bilstm_iters, 6)
        args.epochs = min(args.epochs, 30)
        if args.max_windows_train == 0:
            args.max_windows_train = 1000
        if args.max_windows_val == 0:
            args.max_windows_val = 300
        if args.max_windows_test == 0:
            args.max_windows_test = 300

    max_tr = args.max_windows_train if args.max_windows_train > 0 else None
    max_va = args.max_windows_val if args.max_windows_val > 0 else None
    max_te = args.max_windows_test if args.max_windows_test > 0 else None

    # ---------------- Stage A: IDBO optimize VMD params ----------------
    print("[A] IDBO optimizing VMD params (num_modes, alpha) via envelope entropy...")

    vmd_cache = {}

    def vmd_fitness(xvec):
        num_modes = int(np.clip(round(xvec[0]), args.num_modes_min, args.num_modes_max))
        alpha = float(np.clip(xvec[1], args.vmd_alpha_min, args.vmd_alpha_max))

        key = (num_modes, round(alpha, 4), args.vmd_entropy_sample, args.vmd_entropy_downsample)
        if key in vmd_cache:
            if args.idbo_verbose:
                print(f"        [Cache hit] K={num_modes} alpha={alpha:.2f}")
            return vmd_cache[key]

        val = vmd_avg_envelope_entropy(
            X_load_train if max_tr is None else X_load_train[:max_tr],
            num_modes=num_modes,
            alpha=alpha,
            sample_size=args.vmd_entropy_sample,
            tau=args.vmd_tau,
            dc=args.vmd_dc,
            init=args.vmd_init,
            tol=args.vmd_tol,
            downsample=args.vmd_entropy_downsample,
            progress_every=args.vmd_entropy_progress_every
        )
        vmd_cache[key] = val
        return val

    lb = [args.num_modes_min, args.vmd_alpha_min]
    ub = [args.num_modes_max, args.vmd_alpha_max]
    is_int = np.array([True, False])

    idbo_vmd = IDBO(
        pop_size=args.idbo_vmd_pop,
        iters=args.idbo_vmd_iters,
        seed=42,
        verbose=args.idbo_verbose,
        log_every=max(1, args.idbo_vmd_iters // 5)
    )
    best_vmd_vec, best_vmd_fit = idbo_vmd.optimize(vmd_fitness, lb, ub, is_int_mask=is_int)

    best_num_modes = int(best_vmd_vec[0])
    best_alpha = float(best_vmd_vec[1])

    print(f"[A] Best VMD params: num_modes={best_num_modes}, alpha={best_alpha:.4f}, fitness={best_vmd_fit:.6f}")

    # ---------------- Stage B: build per-IMF datasets ----------------
    print("[B] Building per-IMF train/val datasets using optimized VMD...")
    X_modes_train, Y_modes_train = build_imf_trainval_from_windows(
        X_load_train, Y_load_train,
        best_num_modes, best_alpha,
        args.vmd_tau, args.vmd_dc, args.vmd_init, args.vmd_tol,
        progress_every=args.vmd_build_progress_every,
        max_windows=max_tr
    )
    X_modes_val, Y_modes_val = build_imf_trainval_from_windows(
        X_load_val, Y_load_val,
        best_num_modes, best_alpha,
        args.vmd_tau, args.vmd_dc, args.vmd_init, args.vmd_tol,
        progress_every=args.vmd_build_progress_every,
        max_windows=max_va
    )

    X_modes_train = [sanitize_arrays(x) for x in X_modes_train]
    X_modes_val = [sanitize_arrays(x) for x in X_modes_val]
    Y_modes_train = [sanitize_arrays(y) for y in Y_modes_train]
    Y_modes_val = [sanitize_arrays(y) for y in Y_modes_val]

    # ---------------- Stage C: IDBO optimize BiLSTM hyperparams ----------------
    print("[C] IDBO optimizing BiLSTM hyperparameters on IMF-1 (reused across IMFs)...")

    best_bilstm_params, best_bilstm_fit = idbo_optimize_bilstm_hparams(
        X_modes_train[0], Y_modes_train[0],
        X_modes_val[0], Y_modes_val[0],
        T, K,
        pop=args.idbo_bilstm_pop,
        iters=args.idbo_bilstm_iters,
        seed=123,
        verbose=args.idbo_verbose
    )

    print("[C] Best BiLSTM params:", best_bilstm_params, "fitness:", best_bilstm_fit)

    with open(os.path.join(args.results_dir, "best_hyperparameters_raw.json"), "w") as f:
        json.dump({
            "vmd": {
                "num_modes": best_num_modes,
                "alpha": best_alpha,
                "tau": args.vmd_tau,
                "dc": args.vmd_dc,
                "init": args.vmd_init,
                "tol": args.vmd_tol
            },
            "bilstm": best_bilstm_params,
            "horizon_K": K,
            "fast_dev": bool(args.fast_dev),
            "max_windows_train": max_tr,
            "max_windows_val": max_va,
            "max_windows_test": max_te,
            "entropy_downsample": args.vmd_entropy_downsample
        }, f, indent=2)

    # ---------------- Stage D: train one BiLSTM per IMF ----------------
    print("[D] Training one BiLSTM per IMF with IDBO-selected hyperparameters...")
    imf_models = []
    for m in range(best_num_modes):
        print(f"  -> IMF {m+1}/{best_num_modes}")

        model = build_bilstm_imf_model(
            T, K,
            hidden_units=best_bilstm_params["hidden_units"],
            lr=best_bilstm_params["lr"],
            weight_decay=best_bilstm_params["weight_decay"],
        )

        ckpt_path = os.path.join(args.results_dir, f"best_imf_{m+1}.h5")
        es = keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=15, restore_best_weights=True, verbose=1
        )
        mc = keras.callbacks.ModelCheckpoint(
            ckpt_path, monitor="val_loss", save_best_only=True, verbose=1
        )

        model.fit(
            X_modes_train[m], Y_modes_train[m],
            validation_data=(X_modes_val[m], Y_modes_val[m]),
            epochs=args.epochs,
            batch_size=best_bilstm_params.get("batch_size", 16),
            callbacks=[es, mc],
            verbose=1
        )

        imf_models.append(model)

    # ---------------- Stage E: leakage-free test decomposition ----------------
    print("[E] Building per-IMF test inputs using optimized VMD on past-only windows...")
    X_modes_test = build_imf_test_from_past(
        X_load_test,
        best_num_modes, best_alpha,
        args.vmd_tau, args.vmd_dc, args.vmd_init, args.vmd_tol,
        progress_every=args.vmd_build_progress_every,
        max_windows=max_te
    )
    X_modes_test = [sanitize_arrays(x) for x in X_modes_test]

    # Align Y_test if we truncated test windows
    if max_te is not None:
        Y_load_test = Y_load_test[:X_modes_test[0].shape[0]]

    # ---------------- Stage F: predict each IMF and reconstruct ----------------
    print("[F] Predicting each IMF and summing for final K-step forecast...")
    Y_pred_test_norm = np.zeros_like(Y_load_test, dtype=np.float32)

    bs = best_bilstm_params.get("batch_size", 16)
    for m in range(best_num_modes):
        pred_m = imf_models[m].predict(X_modes_test[m], batch_size=bs, verbose=0)
        Y_pred_test_norm += pred_m.astype(np.float32)

    # ---------------- Stage G: denormalize and save ----------------
    Y_true_test_norm = Y_load_test

    Y_pred_test = Y_pred_test_norm * load_std + load_mean
    Y_true_test = Y_true_test_norm * load_std + load_mean

    np.save(os.path.join(args.results_dir, "Y_true_test.npy"), Y_true_test)
    np.save(os.path.join(args.results_dir, "Y_pred_test.npy"), Y_pred_test)

    print("Saved denormalized test outputs to:", args.results_dir)


if __name__ == "__main__":
    main()
