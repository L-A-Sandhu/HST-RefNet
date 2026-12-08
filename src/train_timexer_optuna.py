# src/train_timexer_optuna.py
#
# TimeXer, load-plus-meteorology (LM) setting.
#
# Exogenous covariates are the 3 country-averaged retained meteorological
# variables (T2M, QV2M, PS), obtained by spatially averaging the gridded
# tensor over (lat, lon). This matches TimeXer's own intended input format
# (a modest number of distinct exogenous variates), rather than the flattened
# 29x36x3 grid used by the generic sequence baselines (LSTM-LM, TCN-LM,
# EDR-LM), which have no native multivariate/exogenous concept.

import os
import json
import argparse
import numpy as np
import optuna
from optuna.importance import get_param_importances

import torch
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader

from src.data_loader import load_dataset
from src.timexer_model import TimeXerModel


# ------------------------ helpers ------------------------ #

def prepare_features_avg(X_feat, X_load):
    """
    X_feat: (N, T, 29, 36, 3) -> spatial mean -> (N, T, 3)
    X_load: (N, T)
    -> combined: (N, T, 4)  [endogenous load first, then 3 exogenous means]
    """
    X_avg = np.nanmean(X_feat, axis=(2, 3))  # (N, T, 3); grid has NaN cells outside Pakistan's mask
    X_load_exp = np.expand_dims(X_load, -1)  # (N, T, 1)
    X_comb = np.concatenate([X_load_exp, X_avg], axis=-1)  # (N, T, 4)
    return X_comb.astype(np.float32)


def sanitize_arrays(*arrays):
    cleaned = []
    for a in arrays:
        a = np.nan_to_num(a, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        cleaned.append(a)
    return cleaned if len(cleaned) > 1 else cleaned[0]


def _adjust_d_model(d_model: int, n_heads: int) -> int:
    if d_model < n_heads:
        d_model = n_heads
    if d_model % n_heads != 0:
        d_model = (d_model // n_heads) * n_heads
        if d_model == 0:
            d_model = n_heads
    return d_model


def _valid_patch_len(T, patch_len):
    patch_len = max(2, min(patch_len, T))
    return patch_len


# ------------------------ wrapper ------------------------ #

class TimeXerSingleOutput:
    def __init__(
        self,
        context_length: int,
        num_exo: int,
        prediction_length: int,
        patch_len: int = 12,
        stride: int = 12,
        d_model: int = 64,
        n_heads: int = 4,
        e_layers: int = 2,
        d_ff: int = 128,
        dropout: float = 0.1,
        lr: float = 1e-4,
        checkpoint_dir: str = "./checkpoints_timexer_lm",
    ):
        self.checkpoint_dir = checkpoint_dir
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.model = TimeXerModel(
            context_length=context_length,
            num_exo=num_exo,
            prediction_length=prediction_length,
            patch_len=patch_len,
            stride=stride,
            d_model=d_model,
            n_heads=n_heads,
            e_layers=e_layers,
            d_ff=d_ff,
            dropout=dropout,
        ).to(self.device)

        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)
        os.makedirs(self.checkpoint_dir, exist_ok=True)

    def _create_loader(self, X, y, batch_size, shuffle):
        X_tensor = torch.tensor(X, dtype=torch.float32)
        if y is not None:
            y_tensor = torch.tensor(y, dtype=torch.float32)
            ds = TensorDataset(X_tensor, y_tensor)
        else:
            ds = TensorDataset(X_tensor)
        return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)

    def _evaluate(self, loader):
        self.model.eval()
        total = 0.0
        with torch.no_grad():
            for past, future in loader:
                past, future = past.to(self.device), future.to(self.device)
                preds = self.model(past)
                total += F.mse_loss(preds, future).item()
        return total / len(loader)

    def save_model(self, filename="best_model.pth"):
        torch.save(self.model.state_dict(), os.path.join(self.checkpoint_dir, filename))

    def train(self, X_train, y_train, X_val, y_val, epochs=50, batch_size=64, patience=5):
        train_loader = self._create_loader(X_train, y_train, batch_size, shuffle=True)
        val_loader = self._create_loader(X_val, y_val, batch_size, shuffle=False)

        best_loss = float("inf")
        no_improve = 0

        for epoch in range(epochs):
            self.model.train()
            total_train_loss = 0.0
            for past, future in train_loader:
                past, future = past.to(self.device), future.to(self.device)
                self.optimizer.zero_grad()
                preds = self.model(past)
                loss = F.mse_loss(preds, future)
                loss.backward()
                self.optimizer.step()
                total_train_loss += loss.item()

            avg_train_loss = total_train_loss / len(train_loader)
            val_loss = self._evaluate(val_loader)
            print(f"Epoch {epoch+1}/{epochs} | Train: {avg_train_loss:.4f} | Val: {val_loss:.4f} | Best: {best_loss:.4f}")

            if val_loss < best_loss:
                best_loss = val_loss
                no_improve = 0
                self.save_model("best_model.pth")
            else:
                no_improve += 1
                if no_improve >= patience:
                    print(f"Early stopping at epoch {epoch+1}.")
                    break

        return best_loss

    def predict(self, X, batch_size=64):
        loader = self._create_loader(X, None, batch_size, shuffle=False)
        self.model.eval()
        all_preds = []
        with torch.no_grad():
            for (past,) in loader:
                past = past.to(self.device)
                preds = self.model(past)
                all_preds.append(preds.cpu().numpy())
        return np.concatenate(all_preds, axis=0)


# ------------------------ Optuna ------------------------ #

def run_optuna(X_train, Y_train, X_val, Y_val, T, num_exo, K, n_trials=100):
    n_val = X_val.shape[0]
    n_small = max(1, int(0.05 * n_val))
    X_val_small, Y_val_small = X_val[:n_small], Y_val[:n_small]

    def objective(trial):
        patch_len = _valid_patch_len(T, trial.suggest_categorical("patch_len", [4, 6, 8, 12, 16, 24]))
        stride = patch_len
        d_model = trial.suggest_categorical("d_model", [32, 64, 128])
        n_heads = trial.suggest_categorical("n_heads", [2, 4, 8])
        e_layers = trial.suggest_int("e_layers", 1, 3)
        d_ff_ratio = trial.suggest_categorical("d_ff_ratio", [2, 4])
        dropout = trial.suggest_categorical("dropout", [0.0, 0.1, 0.2])
        lr = trial.suggest_float("lr", 1e-5, 5e-3, log=True)

        d_model_eff = _adjust_d_model(d_model, n_heads)
        d_ff = max(d_model_eff, int(d_model_eff * d_ff_ratio))

        model = TimeXerSingleOutput(
            context_length=T, num_exo=num_exo, prediction_length=K,
            patch_len=patch_len, stride=stride, d_model=d_model_eff,
            n_heads=n_heads, e_layers=e_layers, d_ff=d_ff, dropout=dropout, lr=lr,
        )
        best_loss = model.train(X_train, Y_train, X_val_small, Y_val_small, epochs=10, batch_size=64, patience=3)

        if not np.isfinite(best_loss):
            raise optuna.TrialPruned("Non-finite loss.")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        trial.set_user_attr("d_model_eff", d_model_eff)
        trial.set_user_attr("d_ff", d_ff)
        trial.set_user_attr("stride", stride)
        return float(best_loss)

    study = optuna.create_study(direction="minimize")
    study.optimize(objective, n_trials=n_trials)
    return study


def train_final_model(params, X_train, Y_train, X_val, Y_val, T, num_exo, K, results_dir):
    d_model_eff = _adjust_d_model(params["d_model"], params["n_heads"])
    d_ff = max(d_model_eff, int(d_model_eff * params["d_ff_ratio"]))
    patch_len = _valid_patch_len(T, params["patch_len"])

    model = TimeXerSingleOutput(
        context_length=T, num_exo=num_exo, prediction_length=K,
        patch_len=patch_len, stride=patch_len, d_model=d_model_eff,
        n_heads=params["n_heads"], e_layers=params["e_layers"], d_ff=d_ff,
        dropout=params["dropout"], lr=params.get("lr", 1e-4),
        checkpoint_dir=results_dir,
    )
    best_val = model.train(X_train, Y_train, X_val, Y_val, epochs=500, batch_size=64, patience=10)
    print(f"Final training best val loss: {best_val:.6f}")
    return model


# ------------------------ main ------------------------ #

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="./data")
    parser.add_argument("--results_dir", type=str, default="../Experiments/TimeXer-LM")
    parser.add_argument("--n_trials", type=int, default=100)
    args = parser.parse_args()

    data = load_dataset(args.data_dir)
    T, K = data["T"], data["K"]

    X_train = prepare_features_avg(data["X_feat_train"], data["X_load_train"])
    X_val = prepare_features_avg(data["X_feat_val"], data["X_load_val"])
    X_test = prepare_features_avg(data["X_feat_test"], data["X_load_test"])
    num_exo = X_train.shape[-1] - 1

    Y_train, Y_val, Y_test = sanitize_arrays(data["Y_load_train"], data["Y_load_val"], data["Y_load_test"])
    X_train, X_val, X_test = sanitize_arrays(X_train, X_val, X_test)

    stats = data["scaling_stats"]
    load_mean = stats["load"]["mean"]
    load_std = (stats["load"]["var"]) ** 0.5

    results_dir = args.results_dir
    os.makedirs(results_dir, exist_ok=True)

    study = run_optuna(X_train, Y_train, X_val, Y_val, T, num_exo, K, n_trials=args.n_trials)
    best_params = study.best_params
    print("Best trial params:", best_params)

    with open(os.path.join(results_dir, "best_hyperparameters.json"), "w") as f:
        json.dump(best_params, f, indent=2)

    importances = get_param_importances(study)
    with open(os.path.join(results_dir, "param_importances.json"), "w") as f:
        json.dump(importances, f, indent=2)

    df_trials = study.trials_dataframe(attrs=("number", "value", "params", "state"))
    df_trials.to_csv(os.path.join(results_dir, "trials.csv"), index=False)

    model = train_final_model(best_params, X_train, Y_train, X_val, Y_val, T, num_exo, K, results_dir)

    Y_pred_test_norm = model.predict(X_test, batch_size=64)
    Y_pred_test = Y_pred_test_norm * load_std + load_mean
    Y_true_test = Y_test * load_std + load_mean

    np.save(os.path.join(results_dir, "Y_true_test.npy"), Y_true_test)
    np.save(os.path.join(results_dir, "Y_pred_test.npy"), Y_pred_test)
    print("Saved denormalized test outputs to", results_dir)


if __name__ == "__main__":
    main()
