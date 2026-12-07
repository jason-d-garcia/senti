"""Acausal crosscoder (Lindsey et al., 2024) and its one-source special case, the SAE.

One shared sparse code f = ReLU(sum_m x_m W_enc[m] + b_enc) reconstructs every source m with its own decoder.
Loss = sum_m ||x_m - x_hat_m||^2 + lam * sum_i f_i * sum_m ||W_dec[m]_i||, so a feature pays sparsity for each
source it writes to and is pushed to drop sources it does not need. A feature's relative decoder norm
||W_dec[lyrics]_i|| / (||W_dec[lyrics]_i|| + ||W_dec[audio]_i||) then says whether it is lyrics-only (~1),
audio-only (~0) or shared (in between). With one source the same code is a standard L1 SAE.
"""
from __future__ import annotations

import torch
from torch import nn


class CrossCoder(nn.Module):
    def __init__(self, dims: list[int], n_feat: int, init_norm: float = 0.1, seed: int = 0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        dec = []
        for d in dims:
            w = torch.randn(n_feat, d, generator=g)
            dec.append(w / w.norm(dim=1, keepdim=True) * init_norm)
        self.W_dec = nn.ParameterList([nn.Parameter(w) for w in dec])
        self.W_enc = nn.ParameterList([nn.Parameter(w.T.clone()) for w in dec])
        self.b_enc = nn.Parameter(torch.zeros(n_feat))
        self.b_dec = nn.ParameterList([nn.Parameter(torch.zeros(d)) for d in dims])

    def encode(self, xs: list[torch.Tensor]) -> torch.Tensor:
        pre = self.b_enc
        for x, W in zip(xs, self.W_enc):
            pre = pre + x @ W
        return torch.relu(pre)

    def decode(self, f: torch.Tensor) -> list[torch.Tensor]:
        return [f @ W + b for W, b in zip(self.W_dec, self.b_dec)]

    def dec_norms(self) -> torch.Tensor:                 # [n_sources, n_feat]
        return torch.stack([W.norm(dim=1) for W in self.W_dec])

    def forward(self, xs):
        f = self.encode(xs)
        return f, self.decode(f)

    def loss(self, xs, lam: float):
        f, xh = self(xs)
        mse = [((a - b) ** 2).sum(-1).mean() for a, b in zip(xh, xs)]
        sparsity = (f * self.dec_norms().sum(0)).sum(-1).mean()
        return sum(mse) + lam * sparsity, {"mse": [m.item() for m in mse], "l0": (f > 0).float().sum(-1).mean().item()}
