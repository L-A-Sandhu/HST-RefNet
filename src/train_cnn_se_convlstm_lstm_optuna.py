# src/train_cnn_se_convlstm_lstm_optuna.py

import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"  # 0=all,1=INFO,2=WARNING,3=ERROR

import gc
import json
import argparse
import logging
import numpy as np
import optuna

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.layers import Layer
from tensorflow.keras import backend as K

from optuna.importance import get_param_importances
from src.data_loader import load_dataset

# Optional: ONNX export
try:
    import tf2onnx
except ImportError:
    tf2onnx = None

# quiet TF C++ logs; Keras fit() still prints epochs with verbose>0
tf.get_logger().setLevel(logging.ERROR)

# ------------------------ Attention layer ------------------------ #

class Attention(Layer):
    """
    Many-to-one temporal attention.
    Input : (batch, time_steps, input_dim)
    Output: (batch, units)
    """

    SCORE_LUONG = "luong"
    SCORE_BAHDANAU = "bahdanau"

    def __init__(self, units=128, score="luong", **kwargs):
        super().__init__(**kwargs)
        if score not in {self.SCORE_LUONG, self.SCORE_BAHDANAU}:
            raise ValueError(
                f"score must be one of [{self.SCORE_LUONG}, {self.SCORE_BAHDANAU}], got {score}"
            )
        self.units = units
        self.score = score

    def build(self, input_shape):
        input_dim = int(input_shape[-1])  # (B, T, F) -> F

        if self.score == self.SCORE_LUONG:
            self.luong_w = layers.Dense(input_dim, use_bias=False, name="luong_w")
            self.luong_dot = layers.Dot(axes=[1, 2], name="attention_score")
        else:
            self.bahdanau_v = layers.Dense(1, use_bias=False, name="bahdanau_v")
            self.bahdanau_w1 = layers.Dense(input_dim, use_bias=False, name="bahdanau_w1")
            self.bahdanau_w2 = layers.Dense(input_dim, use_bias=False, name="bahdanau_w2")
            self.bahdanau_repeat = layers.RepeatVector(input_shape[1])
            self.bahdanau_tanh = layers.Activation("tanh", name="bahdanau_tanh")
            self.bahdanau_add = layers.Add()

        self.h_t = layers.Lambda(
            lambda x: x[:, -1, :], output_shape=(input_dim,), name="last_hidden_state"
        )
        self.softmax_normalizer = layers.Activation("softmax", name="attention_weight")
        self.dot_context = layers.Dot(axes=[1, 1], name="context_vector")
        self.concat_c_h = layers.Concatenate(name="attention_output")
        self.w_c = layers.Dense(
            self.units, use_bias=False, activation="tanh", name="attention_vector"
        )

        super().build(input_shape)

    def call(self, inputs, training=None):
        h_s = inputs                       # (B, T, F)
        h_t = self.h_t(h_s)                # (B, F)

        if self.score == self.SCORE_LUONG:
            score = self.luong_dot([h_t, self.luong_w(h_s)])  # (B, T)
        else:
            a1 = self.bahdanau_w1(h_t)     # (B, F)
            a2 = self.bahdanau_w2(h_s)     # (B, T, F)
            a1 = self.bahdanau_repeat(a1)  # (B, T, F)
            score = self.bahdanau_tanh(self.bahdanau_add([a1, a2]))  # (B, T, F)
            score = self.bahdanau_v(score)                           # (B, T, 1)
            score = K.squeeze(score, axis=-1)                        # (B, T)

        alpha_s = self.softmax_normalizer(score)           # (B, T)
        context_vector = self.dot_context([h_s, alpha_s])  # (B, F)
        a_t = self.w_c(self.concat_c_h([context_vector, h_t]))  # (B, units)
        return a_t

    def compute_output_shape(self, input_shape):
        return (input_shape[0], self.units)

    def get_config(self):
        config = super().get_config()
        config.update({"units": self.units, "score": self.score})
        return config


# ------------------------ helpers ------------------------ #

def sanitize_arrays(*arrays):
    """Replace NaN/±inf with 0 and cast to float32."""
    cleaned = []
    for a in arrays:
        a = np.nan_to_num(a, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        cleaned.append(a)
    return cleaned if len(cleaned) > 1 else cleaned[0]


def prepare_inputs_for_cnn(X_feat, X_load):
    """
    X_feat: (N, T, 29, 36, 3)
    X_load: (N, T)
    frames_input: (N, T, 29, 36, 3)
    load_input:   (N, T, 1)
    """
    X_frames = X_feat.astype(np.float32)
    X_load_seq = np.expand_dims(X_load.astype(np.float32), axis=-1)
    return X_frames, X_load_seq


# ---------- memmap + diverse index selection ---------- #

def ensure_memmap_cache(data_dir):
    """
    If memmap_cache exists, load meta.
    Otherwise, call load_dataset once, sanitize, write .npy + meta.json.
    """
    memmap_dir = os.path.join(data_dir, "memmap_cache")
    meta_path = os.path.join(memmap_dir, "meta.json")

    if os.path.exists(meta_path):
        with open(meta_path, "r") as f:
            meta = json.load(f)
        return meta, memmap_dir

    os.makedirs(memmap_dir, exist_ok=True)
    print("Memmap cache not found. Building it once from load_dataset...")

    data = load_dataset(data_dir)
    T = data["T"]
    K = data["K"]

    X_feat_train = data["X_feat_train"]
    X_feat_val   = data["X_feat_val"]
    X_feat_test  = data["X_feat_test"]

    X_load_train = data["X_load_train"]
    X_load_val   = data["X_load_val"]
    X_load_test  = data["X_load_test"]

    Y_train = data["Y_load_train"]
    Y_val   = data["Y_load_val"]
    Y_test  = data["Y_load_test"]

    stats = data["scaling_stats"]
    load_mean = float(stats["load"]["mean"])
    load_std  = float((stats["load"]["var"]) ** 0.5)

    # prepare + sanitize
    X_frames_train, X_load_seq_train = prepare_inputs_for_cnn(X_feat_train, X_load_train)
    X_frames_val,   X_load_seq_val   = prepare_inputs_for_cnn(X_feat_val,   X_load_val)
    X_frames_test,  X_load_seq_test  = prepare_inputs_for_cnn(X_feat_test,  X_load_test)

    (X_frames_train, X_frames_val, X_frames_test) = sanitize_arrays(
        X_frames_train, X_frames_val, X_frames_test
    )
    (X_load_seq_train, X_load_seq_val, X_load_seq_test) = sanitize_arrays(
        X_load_seq_train, X_load_seq_val, X_load_seq_test
    )
    Y_train, Y_val, Y_test = sanitize_arrays(Y_train, Y_val, Y_test)

    # write memmapped .npy files
    np.save(os.path.join(memmap_dir, "X_frames_train.npy"), X_frames_train)
    np.save(os.path.join(memmap_dir, "X_frames_val.npy"),   X_frames_val)
    np.save(os.path.join(memmap_dir, "X_frames_test.npy"),  X_frames_test)

    np.save(os.path.join(memmap_dir, "X_load_train.npy"), X_load_seq_train)
    np.save(os.path.join(memmap_dir, "X_load_val.npy"),   X_load_seq_val)
    np.save(os.path.join(memmap_dir, "X_load_test.npy"),  X_load_seq_test)

    np.save(os.path.join(memmap_dir, "Y_train.npy"), Y_train)
    np.save(os.path.join(memmap_dir, "Y_val.npy"),   Y_val)
    np.save(os.path.join(memmap_dir, "Y_test.npy"),  Y_test)

    meta = {
        "T": int(T),
        "K": int(K),
        "frames_shape": list(X_frames_train.shape[1:]),
        "load_shape":   list(X_load_seq_train.shape[1:]),
        "y_shape":      list(Y_train.shape[1:]),
        "load_mean":    load_mean,
        "load_std":     load_std,
    }
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)

    # free RAM
    del (X_frames_train, X_frames_val, X_frames_test,
         X_load_seq_train, X_load_seq_val, X_load_seq_test,
         Y_train, Y_val, Y_test, data)
    gc.collect()

    print("Memmap cache built at", memmap_dir)
    return meta, memmap_dir


def load_memmaps(memmap_dir):
    names = [
        "X_frames_train", "X_frames_val", "X_frames_test",
        "X_load_train",   "X_load_val",   "X_load_test",
        "Y_train",        "Y_val",        "Y_test",
    ]
    mm = {}
    for name in names:
        path = os.path.join(memmap_dir, name + ".npy")
        mm[name] = np.load(path, mmap_mode="r")
    return mm


def select_diverse_indices_from_load(X_load_train, frac=0.3, seed=42, downsample_step=1):
    """
    Greedy farthest-point subset on load trajectories.
    X_load_train: (N, T, 1)
    Returns ~frac*N indices that are spread out in load-space.
    """
    loads = np.asarray(X_load_train)[..., 0]  # (N, T)
    if downsample_step > 1:
        loads = loads[:, ::downsample_step]

    N = loads.shape[0]
    m = max(1, int(frac * N))

    rng = np.random.RandomState(seed)
    first = rng.randint(N)
    selected = [first]

    # track min distance^2 to current selected set
    dist = np.full(N, np.inf, dtype=np.float64)

    for _ in range(1, m):
        diff = loads - loads[selected[-1]]
        d = np.einsum("ij,ij->i", diff, diff)  # squared L2
        dist = np.minimum(dist, d)
        next_idx = int(dist.argmax())
        selected.append(next_idx)

    return np.array(selected, dtype=np.int64)


def make_tf_dataset_from_memmap(
    X_frames, X_load, Y,
    batch_size=32,
    shuffle=True,
    max_samples=None,
    shuffle_buffer=1024,
    indices=None,
):
    """
    Build tf.data.Dataset that streams from memmapped numpy arrays.
    If indices is not None, restrict to that subset (e.g., 30 % diverse train).
    """
    if indices is None:
        base_idx = np.arange(X_frames.shape[0], dtype=np.int64)
    else:
        base_idx = np.array(indices, dtype=np.int64)

    if max_samples is not None:
        base_idx = base_idx[:max_samples]

    N = base_idx.shape[0]
    frames_shape = X_frames.shape[1:]
    load_shape   = X_load.shape[1:]
    y_shape      = Y.shape[1:]

    idx_ds = tf.data.Dataset.from_tensor_slices(base_idx)
    if shuffle:
        idx_ds = idx_ds.shuffle(buffer_size=min(shuffle_buffer, N))

    def _py_get(idx):
        i = int(idx)
        return X_frames[i], X_load[i], Y[i]

    def _tf_map(idx):
        xf, xl, y = tf.numpy_function(
            _py_get,
            [idx],
            [tf.float32, tf.float32, tf.float32],
        )
        xf.set_shape(frames_shape)
        xl.set_shape(load_shape)
        y.set_shape(y_shape)
        return (xf, xl), y

    ds = idx_ds.map(_tf_map, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(batch_size, drop_remainder=False)
    ds = ds.prefetch(tf.data.AUTOTUNE)
    return ds


# ------------------------ model ------------------------ #

def build_cnn_se_convlstm_lstm_model(frames_shape, load_shape, T, K, params):
    """
    frames_shape: (T, 29, 36, 3)
    load_shape:   (T, 1)
    Output:       (batch, K)
    """

    base_filters        = params["base_filters"]
    se_depth            = params["se_depth"]
    dense_units         = params["dense_units"]
    dropout_rate        = params["dropout_rate"]
    residual_op         = params["residual_op"]           # "add" or "mul"
    conv3d_activation   = params["conv3d_activation"]
    convlstm_activation = params["convlstm_activation"]
    att_key_dim         = params["att_key_dim"]
    att_score           = params["att_score"]

    frames_inp = keras.Input(shape=frames_shape, name="frames")
    load_inp   = keras.Input(shape=load_shape,   name="load_seq")

    H_prime = (frames_shape[1] + 1) // 2
    W_prime = (frames_shape[2] + 1) // 2

    # 3D CNN encoder
    x = layers.Conv3D(
        filters=base_filters,
        kernel_size=(3, 3, 3),
        strides=(1, 2, 2),
        padding="same",
        activation=conv3d_activation,
        name="enc_conv3d_1",
    )(frames_inp)   # (B, T, H', W', base_filters)

    # Residual ConvLSTM stack
    for d in range(se_depth):
        residual = x

        h_half = layers.ConvLSTM2D(
            filters=max(1, base_filters // 2),
            kernel_size=(3, 3),
            padding="same",
            return_sequences=True,
            activation=convlstm_activation,
            name=f"conv_lstm_half_{d}",
        )(x)

        h = layers.ConvLSTM2D(
            filters=base_filters,
            kernel_size=(3, 3),
            padding="same",
            return_sequences=True,
            activation=convlstm_activation,
            name=f"conv_lstm_full_{d}",
        )(h_half)

        if residual_op == "add":
            x = layers.Add(name=f"res_add_{d}")([residual, h])
        else:
            x = layers.Multiply(name=f"res_mul_{d}")([residual, h])

        x = layers.Dropout(dropout_rate, name=f"res_dropout_{d}")(x)

    # Broadcast load volume
    load_exp = layers.Lambda(
        lambda t: tf.expand_dims(tf.expand_dims(t, axis=2), axis=3),
        name="load_expand",
    )(load_inp)  # (B, T, 1, 1, 1)

    load_tiled = layers.Lambda(
        lambda t: tf.tile(t, [1, 1, H_prime, W_prime, 1]),
        name="load_tile",
    )(load_exp)  # (B, T, H', W', 1)

    fused = layers.Concatenate(axis=-1, name="fuse_frames_load")(
        [x, load_tiled]
    )  # (B, T, H', W', base_filters + 1)

    # Flatten spatial for temporal attention
    def merge_spatial(t):
        shape = tf.shape(t)
        b = shape[0]
        t_steps = shape[1]
        h = shape[2]
        w = shape[3]
        c = shape[4]
        return tf.reshape(t, (b, t_steps, h * w * c))

    fused_seq = layers.Lambda(
        merge_spatial, name="flatten_spatial_for_attention"
    )(fused)  # (B, T, H'*W'*(base_filters+1))

    fused_seq_red = layers.TimeDistributed(
        layers.Dense(att_key_dim, activation="linear"),
        name="att_feature_projection",
    )(fused_seq)  # (B, T, att_key_dim)

    att_vec = Attention(
        units=att_key_dim,
        score=att_score,
        name="temporal_load_attention",
    )(fused_seq_red)  # (B, att_key_dim)

    load_last = layers.Lambda(
        lambda t: t[:, -1, :], name="last_load_step"
    )(load_inp)  # (B, 1)

    load_embed = layers.Dense(
        units=8, activation="relu", name="load_embedding"
    )(load_last)  # (B, 8)

    z = layers.Concatenate(name="att_plus_load")([att_vec, load_embed])

    y = layers.Dense(dense_units, activation="relu", name="dense_head")(z)
    y = layers.Dropout(dropout_rate, name="head_dropout")(y)
    out = layers.Dense(K, activation="linear", name="output")(y)

    model = keras.Model(
        inputs=[frames_inp, load_inp],
        outputs=out,
        name="CNN_Conv3D_ConvLSTM_LoadAttention",
    )

    optimizer = keras.optimizers.Adam(learning_rate=1e-3, clipnorm=1.0)
    model.compile(optimizer=optimizer, loss="mse", metrics=["mse"])
    return model


# ------------------------ Optuna search ------------------------ #

def run_optuna(memmaps, T, K, n_trials=20, train_frac_for_search=0.3):
    X_frames_train = memmaps["X_frames_train"]
    X_load_train   = memmaps["X_load_train"]
    Y_train        = memmaps["Y_train"]
    X_frames_val   = memmaps["X_frames_val"]
    X_load_val     = memmaps["X_load_val"]
    Y_val          = memmaps["Y_val"]

    # 5 % of val for quick objective
    n_val = X_frames_val.shape[0]
    n_small = max(1, int(0.05 * n_val))

    # 30 % diverse training indices (based on load patterns)
    train_idx = select_diverse_indices_from_load(
        X_load_train,
        frac=train_frac_for_search,
        seed=42,
        downsample_step=1,
    )

    frames_shape = X_frames_train.shape[1:]
    load_shape   = X_load_train.shape[1:]

    def objective(trial):
        tf.keras.backend.clear_session()
        gc.collect()

        params = {
            "base_filters": trial.suggest_categorical(
                "base_filters", [8, 16, 32]
            ),
            "se_depth": trial.suggest_int(
                "se_depth", 1, 8
            ),
            "dense_units": trial.suggest_categorical(
                "dense_units", [8, 16, 32, 64, 96, 128, 256, 512]
            ),
            "dropout_rate": trial.suggest_float(
                "dropout_rate", 0.0, 0.8
            ),
            "residual_op": trial.suggest_categorical(
                "residual_op", ["add", "mul"]
            ),
            "conv3d_activation": trial.suggest_categorical(
                "conv3d_activation", ["relu", "elu", "selu"]
            ),
            "convlstm_activation": trial.suggest_categorical(
                "convlstm_activation", ["tanh", "relu"]
            ),
            "att_key_dim": trial.suggest_categorical(
                "att_key_dim", [32, 64, 128, 256, 512]
            ),
            "att_score": trial.suggest_categorical(
                "att_score", ["luong", "bahdanau"]
            ),
        }

        model = build_cnn_se_convlstm_lstm_model(
            frames_shape, load_shape, T, K, params
        )

        train_ds = make_tf_dataset_from_memmap(
            X_frames_train, X_load_train, Y_train,
            batch_size=32, shuffle=True, indices=train_idx,
        )
        val_ds_small = make_tf_dataset_from_memmap(
            X_frames_val, X_load_val, Y_val,
            batch_size=32, shuffle=False, max_samples=n_small,
        )

        es = keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=3,
            restore_best_weights=True,
            verbose=2,
        )

        model.fit(
            train_ds,
            validation_data=val_ds_small,
            epochs=10,
            callbacks=[es],
            verbose=2,  # show epochs
        )

        loss, _ = model.evaluate(val_ds_small, verbose=2)
        if not np.isfinite(loss):
            raise optuna.TrialPruned("Non-finite loss encountered.")
        return float(loss)

    study = optuna.create_study(direction="minimize")
    study.optimize(objective, n_trials=n_trials)
    return study


def train_final_model(params, memmaps, T, K, results_dir):

    tf.keras.backend.clear_session()
    gc.collect()

    X_frames_train = memmaps["X_frames_train"]
    X_load_train   = memmaps["X_load_train"]
    Y_train        = memmaps["Y_train"]
    X_frames_val   = memmaps["X_frames_val"]
    X_load_val     = memmaps["X_load_val"]
    Y_val          = memmaps["Y_val"]

    frames_shape = X_frames_train.shape[1:]
    load_shape   = X_load_train.shape[1:]

    model = build_cnn_se_convlstm_lstm_model(
        frames_shape, load_shape, T, K, params
    )

    ckpt_path = os.path.join(results_dir, "best_cnn_se_convlstm_lstm_model.h5")
    es = keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=10,
        restore_best_weights=True,
        verbose=2,
    )
    mc = keras.callbacks.ModelCheckpoint(
        ckpt_path,
        monitor="val_loss",
        save_best_only=True,
        save_weights_only=False,
        verbose=2,
    )

    train_ds = make_tf_dataset_from_memmap(
        X_frames_train, X_load_train, Y_train,
        batch_size=32, shuffle=True,
    )
    val_ds = make_tf_dataset_from_memmap(
        X_frames_val, X_load_val, Y_val,
        batch_size=32, shuffle=False,
    )

    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=500,
        callbacks=[es, mc],
        verbose=2,
    )

    return model, ckpt_path


def export_onnx(model, T, frames_shape, load_shape, onnx_path):
    if tf2onnx is None:
        print("tf2onnx not installed; skipping ONNX export.")
        return

    frames_spec = tf.TensorSpec((None,) + tuple(frames_shape),
                                tf.float32, name="frames")
    load_spec   = tf.TensorSpec((None,) + tuple(load_shape),
                                tf.float32, name="load_seq")

    model_proto, _ = tf2onnx.convert.from_keras(
        model,
        input_signature=(frames_spec, load_spec),
        opset=13,
    )
    with open(onnx_path, "wb") as f:
        f.write(model_proto.SerializeToString())
    print("Saved ONNX model to", onnx_path)


# ------------------------ main ------------------------ #

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data_dir",
        type=str,
        default="./data",
        help="Path to folder containing numpy data and scaling_stats.json",
    )
    parser.add_argument(
        "--results_dir",
        type=str,
        default="./Results/CNN_SE_ConvLSTM_LSTM",
        help="Path to folder where results (models, outputs) will be saved",
    )
    parser.add_argument(
        "--n_trials",
        type=int,
        default=10,
        help="Number of Optuna trials",
    )
    args = parser.parse_args()

    meta, memmap_dir = ensure_memmap_cache(args.data_dir)
    memmaps = load_memmaps(memmap_dir)

    T = meta["T"]
    K = meta["K"]
    load_mean = meta["load_mean"]
    load_std  = meta["load_std"]

    results_dir = args.results_dir
    os.makedirs(results_dir, exist_ok=True)

    # Optuna on ~30 % diverse train
    study = run_optuna(
        memmaps,
        T,
        K,
        n_trials=args.n_trials,
        train_frac_for_search=0.3,
    )
    best_params = study.best_params
    print("Best trial params:", best_params)

    with open(os.path.join(results_dir, "best_hyperparameters_raw.json"), "w") as f:
        json.dump(best_params, f, indent=2)
    with open(os.path.join(results_dir, "best_hyperparameters_parsed.json"), "w") as f:
        json.dump(best_params, f, indent=2)

    importances = get_param_importances(study)
    with open(os.path.join(results_dir, "cnn_se_convlstm_lstm_param_importances.json"), "w") as f:
        json.dump(importances, f, indent=2)
    with open(os.path.join(results_dir, "cnn_se_convlstm_lstm_param_importances.csv"), "w") as f:
        f.write("param,importance\n")
        for k, v in importances.items():
            f.write(f"{k},{v}\n")

    df_trials = study.trials_dataframe(attrs=("number", "value", "params", "state"))
    df_trials.to_csv(os.path.join(results_dir, "cnn_se_convlstm_lstm_trials.csv"), index=False)

    # Final training on full train
    model, ckpt_path = train_final_model(
        best_params,
        memmaps,
        T,
        K,
        results_dir,
    )
    print(f"Final model checkpoint: {ckpt_path}")

    # Test inference (streamed)
    X_frames_test = memmaps["X_frames_test"]
    X_load_test   = memmaps["X_load_test"]
    Y_test_mm     = memmaps["Y_test"]

    test_ds = make_tf_dataset_from_memmap(
        X_frames_test, X_load_test, Y_test_mm,
        batch_size=8, shuffle=False,
    )

    Y_pred_test_norm = model.predict(test_ds)
    Y_true_test_norm = np.array(Y_test_mm)

    Y_pred_test = Y_pred_test_norm * load_std + load_mean
    Y_true_test = Y_true_test_norm * load_std + load_mean

    np.save(os.path.join(results_dir, "Y_true_test.npy"), Y_true_test)
    np.save(os.path.join(results_dir, "Y_pred_test.npy"), Y_pred_test)
    print("Saved denormalized test outputs to", results_dir)

    frames_shape = X_frames_test.shape[1:]
    load_shape   = X_load_test.shape[1:]
    onnx_path = os.path.join(results_dir, "best_cnn_se_convlstm_lstm_model.onnx")
    export_onnx(model, T, frames_shape, load_shape, onnx_path)


if __name__ == "__main__":
    main()
