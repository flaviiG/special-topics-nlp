import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class CausalSelfAttention(nn.Module):
    def __init__(self, n_embd, n_head, block_size, dropout=0.0):
        super().__init__()
        assert n_embd % n_head == 0, "n_embd must be divisible by n_head"
        self.n_head = n_head
        self.n_embd = n_embd
        self.hs = n_embd // n_head

        # Q, K, V projections
        self.Wq = nn.Linear(n_embd, n_embd)
        self.Wk = nn.Linear(n_embd, n_embd)
        self.Wv = nn.Linear(n_embd, n_embd)

        # output projection back to model width
        self.Wo = nn.Linear(n_embd, n_embd)

        self.attn_drop = nn.Dropout(dropout)
        self.resid_drop = nn.Dropout(dropout)

        # causal mask as a buffer
        mask = torch.tril(torch.ones(block_size, block_size))
        self.register_buffer("mask", mask)

    def forward(self, x):
        # x: [B, T, C]
        B, T, C = x.shape

        # projections -> [B, T, C]
        q = self.Wq(x)
        k = self.Wk(x)
        v = self.Wv(x)

        # split into heads: [B, T, C] -> [B, T, n_head, hs] -> [B, n_head, T, hs]
        q = q.view(B, T, self.n_head, self.hs).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.hs).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.hs).transpose(1, 2)

        # scaled dot-product scores: [B, n_head, T, T]
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.hs)

        # causal mask: positions j > i get -inf so softmax sends them to 0
        m = self.mask[:T, :T]                    # [T, T]
        scores = scores.masked_fill(m == 0, float("-inf"))

        # stable softmax: subtract row max before exp
        scores = scores - scores.max(dim=-1, keepdim=True).values
        A = F.softmax(scores, dim=-1)
        A = self.attn_drop(A)

        # per-head output and merge: [B, n_head, T, hs] -> [B, T, C]
        yh = A @ v
        y = yh.transpose(1, 2).contiguous().view(B, T, C)

        # output projection
        y = self.Wo(y)
        y = self.resid_drop(y)
        return y


class MLP(nn.Module):
    def __init__(self, n_embd, dropout=0.0):
        super().__init__()
        self.fc1 = nn.Linear(n_embd, 4 * n_embd)
        self.fc2 = nn.Linear(4 * n_embd, n_embd)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        x = self.fc1(x)
        x = F.gelu(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class TransformerBlock(nn.Module):
    def __init__(self, n_embd, n_head, block_size, dropout=0.0):
        super().__init__()
        self.ln1 = nn.LayerNorm(n_embd)
        self.attn = CausalSelfAttention(n_embd, n_head, block_size, dropout)
        self.ln2 = nn.LayerNorm(n_embd)
        self.mlp = MLP(n_embd, dropout)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x
