# src/train_itransformer_load_only.py

import os
import json
import argparse
import numpy as np
import optuna
from optuna.importance import get_param_importances

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader

from src.data_loader import load_dataset


# ------------------------ helpers ------------------------ #

def sanitize_arrays(*arrays):
    """Replace NaN/±inf with 0 and cast to float32."""
    cleaned = []
    for a in arrays:
        a = np.nan_to_num(a, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        cleaned.append(a)
    return cleaned if len(cleaned) > 1 else cleaned[0]


def _adjust_d_model(d_model: int, n_heads: int) -> int:
    """Ensure d_model is divisible by n_heads."""
    if d_model < n_heads:
        d_model = n_heads
    if d_model % n_heads != 0:
        d_model = (d_model // n_heads) * n_heads
        if d_model == 0:
            d_model = n_heads
    return d_model


def _denormalize(data, mean_val, std_val):
    """Simple z-score denormalization."""
    return data * std_val + mean_val


# ------------------------ iTransformer architecture ------------------------ #

class InvertedTransformerEncoderLayer(nn.Module):
    """
    Single Transformer encoder layer over temporal dimension.
    Input: x shape [B, T, d_model], attention across T.
    """

    def __init__(self, d_model, n_heads, dim_feedforward=512, dropout=0.1):
        super().__init__()
        self.mha = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=n_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout2 = nn.Dropout(dropout)
        self.relu = nn.ReLU()

    def forward(self, x):
        # x: [B, T, d_model]
        attn_output, _ = self.mha(x, x, x)
        x = x + attn_output
        x = self.norm1(x)

        ff = self.linear1(x)
        ff = self.relu(ff)
        ff = self.dropout(ff)
        ff = self.linear2(ff)
        x = x + ff
        x = self.norm2(x)
        return x


class InvertedTransformerEncoder(nn.Module):
    """
    Stack of encoder layers.
    """

    def __init__(
        self,
        d_model,
        n_heads,
        num_layers,
        dim_feedforward=512,
        dropout=0.1,
    ):
        super().__init__()
        self.layers = nn.ModuleList(
            [
                InvertedTransformerEncoderLayer(
                    d_model=d_model,
                    n_heads=n_heads,
                    dim_feedforward=dim_feedforward,
                    dropout=dropout,
                )
                for _ in range(num_layers)
            ]
        )

    def forward(self, x):
        # x: [B, T, d_model]
        for layer in self.layers:
            x = layer(x)
        return x


class iTransformerSingleOutput(nn.Module):
    """
    iTransformer-style model:
      - input: [B, T, F]
      - projection to d_model
      - temporal self-attention encoder
      - take last step embedding -> linear -> K outputs.
    """

    def __init__(
        self,
        context_length,
        num_features,
        prediction_length,
        d_model,
        n_heads,
        num_encoder_layers,
        dim_feedforward=512,
        dropout=0.1,
        lr=1e-3,
        device=None,
    ):
        super().__init__()
        self.context_length = context_length
        self.num_features = num_features
        self.prediction_length = prediction_length

        self.input_projection = nn.Linear(num_features, d_model)
        self.encoder = InvertedTransformerEncoder(
            d_model=d_model,
            n_heads=n_heads,
            num_layers=num_encoder_layers,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
        )
        self.dropout = nn.Dropout(dropout)
        self.output_head = nn.Linear(d_model, prediction_length)

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.to(self.device)

        self.optimizer = torch.optim.Adam(self.parameters(), lr=lr)

    # ---------- training utils ---------- #

    def _create_loader(self, X, Y, batch_size, shuffle):
        X_tensor = torch.from_numpy(X).float()
        if Y is not None:
            Y_tensor = torch.from_numpy(Y).float()
            ds = TensorDataset(X_tensor, Y_tensor)
        else:
            ds = TensorDataset(X_tensor)
        return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)

    def forward(self, x):
        # x: [B, T, F]
        h = self.input_projection(x)          # [B, T, d_model]
        h = self.encoder(h)                   # [B, T, d_model]
        h_last = h[:, -1, :]                  # [B, d_model]
        h_last = self.dropout(h_last)
        out = self.output_head(h_last)        # [B, K]
        return out

    def _evaluate(self, loader):
        self.eval()
        losses = []
        with torch.no_grad():
            for past, future in loader:
                past = past.to(self.device)
                future = future.to(self.device)
                preds = self(past)
                loss = F.mse_loss(preds, future)
                losses.append(loss.item())
        return float(np.mean(losses))

    def train_model(
        self,
        X_train,
        Y_train,
        X_val,
        Y_val,
        epochs=10,
        batch_size=64,
        patience=3,
    ):
        train_loader = self._create_loader(X_train, Y_train, batch_size, shuffle=True)
        val_loader = self._create_loader(X_val, Y_val, batch_size, shuffle=False)

        best_loss = float("inf")
        no_improve = 0

        for epoch in range(epochs):
            self.train()
            total_train_loss = 0.0

            for past, future in train_loader:
                past = past.to(self.device)
                future = future.to(self.device)

                self.optimizer.zero_grad()
                preds = self(past)
                loss = F.mse_loss(preds, future)
                loss.backward()
                self.optimizer.step()
                total_train_loss += loss.item()

            avg_train_loss = total_train_loss / len(train_loader)
            val_loss = self._evaluate(val_loader)

            print(
                f"Epoch {epoch+1}/{epochs} | "
                f"Train Loss: {avg_train_loss:.4f} | "
                f"Val Loss: {val_loss:.4f} | "
                f"Best: {best_loss:.4f}"
            )

            if val_loss < best_loss:
                best_loss = val_loss
                no_improve = 0
                self.save_model("best_model.pth")
            else:
                no_improve += 1
                if no_improve >= patience:
                    print(
                        f"Early stopping at epoch {epoch+1}, "
                        f"val_loss did not improve for {patience} epochs."
                    )
                    break

        return best_loss

    def save_model(self, path):
        torch.save(self.state_dict(), path)

    def load_model(self, path):
        state = torch.load(path, map_location=self.device)
        self.load_state_dict(state)

    def predict(self, X: np.ndarray, batch_size: int = 16) -> np.ndarray:
        loader = self._create_loader(X, None, batch_size, shuffle=False)
        self.eval()
        all_preds = []
        with torch.no_grad():
            for (past,) in loader:
                past = past.to(self.device)
                preds = self(past)
                all_preds.append(preds.cpu().numpy())
        return np.concatenate(all_preds, axis=0)

    def evaluate(
        self,
        X_test: np.ndarray,
        y_test: np.ndarray,
        mean_val: float,
        std_val: float,
        batch_size: int = 16,
    ) -> dict:
        y_pred_norm = self.predict(X_test, batch_size=batch_size)
        y_test_denorm = _denormalize(y_test, mean_val, std_val)
        y_pred_denorm = _denormalize(y_pred_norm, mean_val, std_val)

        mse = ((y_test_denorm - y_pred_denorm) ** 2).mean()
        mae = np.abs(y_test_denorm - y_pred_denorm).mean()
        return {
            "MSE": float(mse),
            "MAE": float(mae),
            "y_true_denorm": y_test_denorm,
            "y_pred_denorm": y_pred_denorm,
        }


# ------------------------ Optuna + training ------------------------ #

def run_optuna(
    X_train,
    Y_train,
    X_val,
    Y_val,
    T,
    K,
    n_trials=50,
    d_model_min=32,
    d_model_max=512,
    num_layers_min=2,
    num_layers_max=8,
    num_heads_min=2,
    num_heads_max=8,
    ff_mult_min=1.0,
    ff_mult_max=4.0,
):
    """
    Optuna search over iTransformer hyperparameters (PyTorch).
    """
    n_val = X_val.shape[0]
    n_small = max(1, int(0.05 * n_val))
    X_val_small = X_val[:n_small]
    Y_val_small = Y_val[:n_small]

    input_dim = X_train.shape[-1]

    def objective(trial):
        d_model = trial.suggest_int("d_model", d_model_min, d_model_max, log=True)
        num_layers = trial.suggest_int("num_layers", num_layers_min, num_layers_max)
        num_heads = trial.suggest_int("num_heads", num_heads_min, num_heads_max)
        ff_mult = trial.suggest_float("ff_mult", ff_mult_min, ff_mult_max)
        dropout_rate = trial.suggest_float("dropout_rate", 0.0, 0.4)
        lr = trial.suggest_float("lr", 1e-5, 5e-3, log=True)

        d_model_eff = _adjust_d_model(d_model, num_heads)
        dim_feedforward = max(d_model_eff, int(d_model_eff * ff_mult))

        model = iTransformerSingleOutput(
            context_length=T,
            num_features=input_dim,
            prediction_length=K,
            d_model=d_model_eff,
            n_heads=num_heads,
            num_encoder_layers=num_layers,
            dim_feedforward=dim_feedforward,
            dropout=dropout_rate,
            lr=lr,
        )

        best_loss = model.train_model(
            X_train,
            Y_train,
            X_val_small,
            Y_val_small,
            epochs=10,
            batch_size=64,
            patience=3,
        )

        if not np.isfinite(best_loss):
            raise optuna.TrialPruned("Non-finite loss encountered.")

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        trial.set_user_attr("d_model_eff", d_model_eff)
        trial.set_user_attr("dim_feedforward", dim_feedforward)

        return float(best_loss)

    study = optuna.create_study(direction="minimize")
    study.optimize(objective, n_trials=n_trials)
    return study


def train_final_model(best_params, X_train, Y_train, X_val, Y_val, T, K, results_dir):
    d_model = best_params["d_model"]
    num_layers = best_params["num_layers"]
    num_heads = best_params["num_heads"]
    ff_mult = best_params["ff_mult"]
    dropout_rate = best_params["dropout_rate"]
    lr = best_params["lr"]

    d_model_eff = _adjust_d_model(d_model, num_heads)
    dim_feedforward = max(d_model_eff, int(d_model_eff * ff_mult))
    input_dim = X_train.shape[-1]

    model = iTransformerSingleOutput(
        context_length=T,
        num_features=input_dim,
        prediction_length=K,
        d_model=d_model_eff,
        n_heads=num_heads,
        num_encoder_layers=num_layers,
        dim_feedforward=dim_feedforward,
        dropout=dropout_rate,
        lr=lr,
    )

    best_loss = model.train_model(
        X_train,
        Y_train,
        X_val,
        Y_val,
        epochs=100,
        batch_size=64,
        patience=10,
    )
    print("Final training best val loss:", best_loss)

    ckpt_path = os.path.join(results_dir, "best_itransformer_load_only.pth")
    torch.save(model.state_dict(), ckpt_path)
    print("Saved final model weights to", ckpt_path)
    return model, ckpt_path


def export_onnx(model, T, input_dim, onnx_path):
    model.eval()
    dummy_input = torch.randn(1, T, input_dim, device=model.device)
    torch.onnx.export(
        model,
        dummy_input,
        onnx_path,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={"input": {0: "batch"}, "output": {0: "batch"}},
        opset_version=13,
    )
    print("Exported ONNX model to", onnx_path)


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
        default="./Experiments/iTransformer_load_only",
        help="Folder where results (models, outputs) will be saved",
    )
    parser.add_argument(
        "--n_trials",
        type=int,
        default=50,
        help="Number of Optuna trials",
    )
    parser.add_argument("--d_model_min", type=int, default=32)
    parser.add_argument("--d_model_max", type=int, default=512)
    parser.add_argument("--num_layers_min", type=int, default=2)
    parser.add_argument("--num_layers_max", type=int, default=8)
    parser.add_argument("--num_heads_min", type=int, default=2)
    parser.add_argument("--num_heads_max", type=int, default=8)
    parser.add_argument("--ff_mult_min", type=float, default=1.0)
    parser.add_argument("--ff_mult_max", type=float, default=4.0)

    args = parser.parse_args()

    # ----- load data -----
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

    # ----- build load-only features: (N, T, 1) -----
    X_train = np.expand_dims(X_load_train.astype(np.float32), axis=-1)
    X_val = np.expand_dims(X_load_val.astype(np.float32), axis=-1)
    X_test = np.expand_dims(X_load_test.astype(np.float32), axis=-1)

    # ----- sanitize -----
    X_train, X_val, X_test = sanitize_arrays(X_train, X_val, X_test)
    Y_load_train, Y_load_val, Y_load_test = sanitize_arrays(
        Y_load_train, Y_load_val, Y_load_test
    )

    results_dir = args.results_dir
    os.makedirs(results_dir, exist_ok=True)

    # ----- Optuna search -----
    study = run_optuna(
        X_train,
        Y_load_train,
        X_val,
        Y_load_val,
        T,
        K,
        n_trials=args.n_trials,
        d_model_min=args.d_model_min,
        d_model_max=args.d_model_max,
        num_layers_min=args.num_layers_min,
        num_layers_max=args.num_layers_max,
        num_heads_min=args.num_heads_min,
        num_heads_max=args.num_heads_max,
        ff_mult_min=args.ff_mult_min,
        ff_mult_max=args.ff_mult_max,
    )
    best_params = study.best_params
    print("Best trial params:", best_params)

    # Save hyperparameters
    with open(os.path.join(results_dir, "best_hyperparameters_raw.json"), "w") as f:
        json.dump(best_params, f, indent=2)
    with open(os.path.join(results_dir, "best_hyperparameters_parsed.json"), "w") as f:
        json.dump(best_params, f, indent=2)

    # importance + trials
    importances = get_param_importances(study)
    with open(os.path.join(results_dir, "itransformer_load_only_param_importances.json"), "w") as f:
        json.dump(importances, f, indent=2)
    with open(os.path.join(results_dir, "itransformer_load_only_param_importances.csv"), "w") as f:
        f.write("param,importance\n")
        for k, v in importances.items():
            f.write(f"{k},{v}\n")

    df_trials = study.trials_dataframe(attrs=("number", "value", "params", "state"))
    df_trials.to_csv(os.path.join(results_dir, "itransformer_load_only_trials.csv"), index=False)

    # ----- final training -----
    model, ckpt_path = train_final_model(
        best_params, X_train, Y_load_train, X_val, Y_load_val, T, K, results_dir
    )
    print(f"Final model checkpoint: {ckpt_path}")

    # ----- test inference -----
    Y_pred_test_norm = model.predict(X_test, batch_size=64)
    Y_true_test_norm = Y_load_test

    Y_pred_test = _denormalize(Y_pred_test_norm, load_mean, load_std)
    Y_true_test = _denormalize(Y_true_test_norm, load_mean, load_std)

    np.save(os.path.join(results_dir, "Y_true_test.npy"), Y_true_test)
    np.save(os.path.join(results_dir, "Y_pred_test.npy"), Y_pred_test)
    print("Saved denormalized test outputs to", results_dir)

    # ----- ONNX export -----
    input_dim = X_train.shape[-1]
    onnx_path = os.path.join(results_dir, "best_itransformer_load_only.onnx")
    export_onnx(model, T, input_dim, onnx_path)


if __name__ == "__main__":
    main()
