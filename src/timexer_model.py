# src/timexer_model.py
#
# Simplified, faithful PyTorch re-implementation of the core mechanism from:
#   "TimeXer: Empowering Transformers for Time Series Forecasting with
#    Exogenous Variables" (NeurIPS 2024).
#
# Core idea reproduced here:
#   - The endogenous (target) series is split into temporal patches and
#     embedded, together with one learnable "global token" that summarizes
#     the whole endogenous series.
#   - Endogenous patch tokens attend to each other (temporal self-attention).
#   - Each exogenous covariate is embedded as a single variate token spanning
#     the full lookback window (variate-as-token, as in iTransformer).
#   - The endogenous global token cross-attends over the exogenous variate
#     tokens, fusing exogenous information into the endogenous representation.
#   - The (updated) endogenous tokens are flattened and projected to the
#     forecast horizon.
#
# This is not a line-for-line port of the official repository; it reproduces
# the architecture's central patch/global-token + exogenous cross-attention
# mechanism in a compact, dependency-free form.

import torch
import torch.nn as nn


class _SelfAttnBlock(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, dropout):
        super().__init__()
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        a, _ = self.attn(x, x, x)
        x = self.norm1(x + self.drop(a))
        f = self.ff(x)
        x = self.norm2(x + self.drop(f))
        return x


class _CrossAttnBlock(nn.Module):
    """Endogenous global token (query) attends over exogenous variate tokens (key/value)."""

    def __init__(self, d_model, n_heads, d_ff, dropout):
        super().__init__()
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, query_token, exo_tokens):
        # query_token: [B, 1, d_model], exo_tokens: [B, C_exo, d_model]
        a, _ = self.attn(query_token, exo_tokens, exo_tokens)
        q = self.norm1(query_token + self.drop(a))
        f = self.ff(q)
        q = self.norm2(q + self.drop(f))
        return q


class TimeXerModel(nn.Module):
    """
    x: [B, T, C]  (C[0] = endogenous target, C[1:] = exogenous covariates, if any)
    output: [B, H]
    """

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
    ):
        super().__init__()
        self.T = context_length
        self.num_exo = num_exo
        self.H = prediction_length
        self.patch_len = patch_len
        self.stride = stride

        n_patches = max(1, (context_length - patch_len) // stride + 1)
        self.n_patches = n_patches

        self.patch_embed = nn.Linear(patch_len, d_model)
        self.global_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.pos_embed = nn.Parameter(torch.randn(1, n_patches + 1, d_model) * 0.02)

        self.self_blocks = nn.ModuleList(
            [_SelfAttnBlock(d_model, n_heads, d_ff, dropout) for _ in range(e_layers)]
        )

        if num_exo > 0:
            self.exo_embed = nn.Linear(context_length, d_model)
            self.cross_blocks = nn.ModuleList(
                [_CrossAttnBlock(d_model, n_heads, d_ff, dropout) for _ in range(e_layers)]
            )

        self.head = nn.Sequential(
            nn.Flatten(start_dim=1),
            nn.Linear((n_patches + 1) * d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, prediction_length),
        )

    def _make_patches(self, endo):
        # endo: [B, T] -> [B, n_patches, patch_len]
        B, T = endo.shape
        patches = endo.unfold(dimension=1, size=self.patch_len, step=self.stride)
        return patches  # [B, n_patches, patch_len]

    def forward(self, x):
        endo = x[:, :, 0]  # [B, T]
        patches = self._make_patches(endo)  # [B, n_patches, patch_len]
        patch_tok = self.patch_embed(patches)  # [B, n_patches, d_model]

        B = x.shape[0]
        glob = self.global_token.expand(B, -1, -1)  # [B, 1, d_model]
        tokens = torch.cat([glob, patch_tok], dim=1)  # [B, n_patches+1, d_model]
        tokens = tokens + self.pos_embed

        if self.num_exo > 0:
            exo = x[:, :, 1:].permute(0, 2, 1)  # [B, C_exo, T]
            exo_tok = self.exo_embed(exo)  # [B, C_exo, d_model]

            for self_blk, cross_blk in zip(self.self_blocks, self.cross_blocks):
                tokens = self_blk(tokens)
                glob_tok = tokens[:, :1, :]
                fused = cross_blk(glob_tok, exo_tok)
                tokens = torch.cat([fused, tokens[:, 1:, :]], dim=1)
        else:
            for self_blk in self.self_blocks:
                tokens = self_blk(tokens)

        out = self.head(tokens)  # [B, H]
        return out
