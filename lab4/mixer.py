import torch
import torch.nn as nn
import torch.nn.functional as F


class TokenMLP(nn.Module):
    def __init__(self, n_tokens, hidden, causal=False):
        super().__init__()
        self.fc1 = nn.Linear(n_tokens, hidden)
        self.fc2 = nn.Linear(hidden, n_tokens)
        self.causal = causal
        if causal:
            assert hidden == n_tokens, "Causal token MLP needs hidden == n_tokens."
            mask = torch.tril(torch.ones(n_tokens, n_tokens))
            self.register_buffer("mask", mask)

    def forward(self, x):
        # x: [B, N, D] -> transpose to put N last so Linear acts on it
        u = x.transpose(1, 2)            # [B, D, N]
        if self.causal:
            u = F.linear(u, self.fc1.weight * self.mask, self.fc1.bias)
        else:
            u = self.fc1(u)              # [B, D, H_tok]
        u = F.gelu(u)
        if self.causal:
            u = F.linear(u, self.fc2.weight * self.mask, self.fc2.bias)
        else:
            u = self.fc2(u)              # [B, D, N]
        return u.transpose(1, 2)         # [B, N, D]


class ChannelMLP(nn.Module):
    def __init__(self, d_features, hidden):
        super().__init__()
        self.fc1 = nn.Linear(d_features, hidden)
        self.fc2 = nn.Linear(hidden, d_features)

    def forward(self, x):
        # x: [B, N, D]
        v = self.fc1(x)                  # [B, N, H_ch]
        v = F.gelu(v)
        v = self.fc2(v)                  # [B, N, D]
        return v


class MixerBlock(nn.Module):
    def __init__(self, n_tokens, d_features, h_tok, h_ch, causal=False):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_features)
        self.token_mlp = TokenMLP(n_tokens, h_tok, causal=causal)
        self.ln2 = nn.LayerNorm(d_features)
        self.channel_mlp = ChannelMLP(d_features, h_ch)

    def forward(self, x):
        x = x + self.token_mlp(self.ln1(x))     # mix positions
        x = x + self.channel_mlp(self.ln2(x))   # mix features
        return x
