import torch
import torch.nn as nn
import torch.nn.functional as F


class SpatialGate(nn.Module):
    def __init__(self, n_tokens, causal=False):
        super().__init__()
        self.proj = nn.Linear(n_tokens, n_tokens)
        self.causal = causal
        if causal:
            mask = torch.tril(torch.ones(n_tokens, n_tokens))
            self.register_buffer("mask", mask)

    def forward(self, z):
        # z: [B, N, D_ff]
        u, v = z.chunk(2, dim=-1)        # each [B, N, D_ff/2]
        v = v.transpose(1, 2)            # [B, D_ff/2, N]
        if self.causal:
            v = F.linear(v, self.proj.weight * self.mask, self.proj.bias)
        else:
            v = self.proj(v)
        v = v.transpose(1, 2)            # [B, N, D_ff/2]
        return u * v                     # gate


class GMLPBlock(nn.Module):
    def __init__(self, n_tokens, d_features, d_ff, causal=False):
        super().__init__()
        assert d_ff % 2 == 0, "d_ff must be even (we split it in half for the gate)."
        self.ln = nn.LayerNorm(d_features)
        self.fc_in = nn.Linear(d_features, d_ff)
        self.gate = SpatialGate(n_tokens, causal=causal)
        self.fc_out = nn.Linear(d_ff // 2, d_features)

    def forward(self, x):
        z = self.ln(x)
        z = self.fc_in(z)                # [B, N, D_ff]
        z = F.gelu(z)
        z = self.gate(z)                 # [B, N, D_ff/2]
        z = self.fc_out(z)               # [B, N, D]
        return x + z
