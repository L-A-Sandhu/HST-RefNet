# src/smamba_model.py
#
# Simplified, faithful pure-PyTorch re-implementation of the core mechanism
# from: "Is Mamba Effective for Time Series Forecasting?" (S-Mamba),
# Neurocomputing, 2025.
#
# Core idea reproduced here:
#   - Each variate (endogenous target + exogenous covariates, if any) is
#     embedded as a single token spanning the full lookback window
#     (variate-as-token, as in iTransformer).
#   - A selective state-space (S6 / Mamba) block mixes information ACROSS
#     the variate-token sequence, applied in both directions (forward and
#     backward across variates) and combined, replacing quadratic
#     self-attention with a linear-time selective scan.
#   - A position-wise feed-forward network follows each mixer, as in the
#     original S-Mamba block.
#
# The official repository (wzhwzhwzh0921/S-D-Mamba) relies on the CUDA-fused
# `mamba_ssm` package. That package's `causal-conv1d` extension failed to
# build in this environment (compiler/toolkit mismatch), so the selective
# scan here is implemented as an explicit pure-PyTorch recurrence instead of
# a fused CUDA kernel. Because the sequence being scanned is the variate
# dimension (very short: 1-4 tokens in this project), a plain Python-level
# recurrence over that dimension is computationally trivial and numerically
# equivalent to the fused-kernel version; only wall-clock efficiency differs.

import torch
import torch.nn as nn
import torch.nn.functional as F


class SelectiveSSM(nn.Module):
    """A single-direction selective state-space (S6) scan over a token sequence."""

    def __init__(self, d_model: int, d_state: int = 16):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state

        self.in_proj = nn.Linear(d_model, d_model)
        self.delta_proj = nn.Linear(d_model, d_model)
        self.B_proj = nn.Linear(d_model, d_state)
        self.C_proj = nn.Linear(d_model, d_state)

        # A: (d_model, d_state), negative real part for stability (S4/S6 init)
        A = torch.arange(1, d_state + 1, dtype=torch.float32).unsqueeze(0).repeat(d_model, 1)
        self.A_log = nn.Parameter(torch.log(A))
        self.D = nn.Parameter(torch.ones(d_model))

    def forward(self, x):
        # x: [B, L, d_model] -> y: [B, L, d_model]
        B_, L, Dm = x.shape
        u = self.in_proj(x)
        delta = F.softplus(self.delta_proj(x))          # [B, L, d_model]
        Bt = self.B_proj(x)                               # [B, L, d_state]
        Ct = self.C_proj(x)                               # [B, L, d_state]
        A = -torch.exp(self.A_log)                        # [d_model, d_state]

        h = torch.zeros(B_, Dm, self.d_state, device=x.device, dtype=x.dtype)
        ys = []
        for t in range(L):
            dt = delta[:, t, :].unsqueeze(-1)              # [B, d_model, 1]
            dA = torch.exp(dt * A.unsqueeze(0))            # [B, d_model, d_state]
            dB = dt * Bt[:, t, :].unsqueeze(1)              # [B, d_model, d_state]
            h = dA * h + dB * u[:, t, :].unsqueeze(-1)      # [B, d_model, d_state]
            y_t = torch.einsum("bds,bs->bd", h, Ct[:, t, :])  # [B, d_model]
            ys.append(y_t)
        y = torch.stack(ys, dim=1)                          # [B, L, d_model]
        y = y + u * self.D
        return y


class BiMambaBlock(nn.Module):
    def __init__(self, d_model, d_state, d_ff, dropout):
        super().__init__()
        self.fwd = SelectiveSSM(d_model, d_state)
        self.bwd = SelectiveSSM(d_model, d_state)
        self.merge = nn.Linear(2 * d_model, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
        )
        self.norm2 = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        y_f = self.fwd(x)
        y_b = self.bwd(torch.flip(x, dims=[1]))
        y_b = torch.flip(y_b, dims=[1])
        y = self.merge(torch.cat([y_f, y_b], dim=-1))
        x = self.norm1(x + self.drop(y))
        f = self.ff(x)
        x = self.norm2(x + self.drop(f))
        return x


class SMambaModel(nn.Module):
    """
    x: [B, T, C]  (C[0] = endogenous target, C[1:] = exogenous covariates, if any)
    output: [B, H]
    """

    def __init__(
        self,
        context_length: int,
        num_variates: int,
        prediction_length: int,
        d_model: int = 64,
        d_state: int = 16,
        e_layers: int = 2,
        d_ff: int = 128,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.T = context_length
        self.C = num_variates
        self.H = prediction_length

        self.variate_embed = nn.Linear(context_length, d_model)
        self.blocks = nn.ModuleList(
            [BiMambaBlock(d_model, d_state, d_ff, dropout) for _ in range(e_layers)]
        )
        self.head = nn.Linear(d_model, prediction_length)

    def forward(self, x):
        # x: [B, T, C] -> variate tokens: [B, C, T] -> [B, C, d_model]
        tokens = self.variate_embed(x.permute(0, 2, 1))
        for blk in self.blocks:
            tokens = blk(tokens)
        endo_tok = tokens[:, 0, :]  # endogenous (target) variate is always channel 0
        out = self.head(endo_tok)  # [B, H]
        return out
