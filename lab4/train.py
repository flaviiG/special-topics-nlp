"""Train evidence for both blocks on a small synthetic task.

Toy task (sequence classification):
  input  x : [B, N, D] random Gaussian
  label  y : 1 if sum_n x[b, n, 0] > 0 else 0

The label depends on a sum across positions, so the model has to mix tokens
to solve it. A pure channel-only model cannot.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from mixer import MixerBlock
from gmlp import GMLPBlock


def make_data(num_samples, N, D):
    x = torch.randn(num_samples, N, D)
    y = (x[:, :, 0].sum(dim=1) > 0).long()
    return x, y


class MixerClassifier(nn.Module):
    def __init__(self, N, D, h_tok, h_ch, n_blocks=2, n_classes=2):
        super().__init__()
        self.blocks = nn.ModuleList(
            [MixerBlock(N, D, h_tok, h_ch) for _ in range(n_blocks)]
        )
        self.head = nn.Linear(D, n_classes)

    def forward(self, x):
        for block in self.blocks:
            x = block(x)
        return self.head(x.mean(dim=1))   # mean-pool over tokens


class GMLPClassifier(nn.Module):
    def __init__(self, N, D, d_ff, n_blocks=2, n_classes=2):
        super().__init__()
        self.blocks = nn.ModuleList(
            [GMLPBlock(N, D, d_ff) for _ in range(n_blocks)]
        )
        self.head = nn.Linear(D, n_classes)

    def forward(self, x):
        for block in self.blocks:
            x = block(x)
        return self.head(x.mean(dim=1))


def train(model, name, X_tr, y_tr, X_te, y_te, epochs=200, lr=1e-2):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    print(f"\n--- training {name} ---")
    for ep in range(epochs + 1):
        opt.zero_grad()
        logits = model(X_tr)
        loss = F.cross_entropy(logits, y_tr)
        loss.backward()
        opt.step()
        if ep % 25 == 0:
            with torch.no_grad():
                tr_acc = (logits.argmax(-1) == y_tr).float().mean().item()
                te_logits = model(X_te)
                te_acc = (te_logits.argmax(-1) == y_te).float().mean().item()
            print(f"epoch {ep:>4} | loss {loss.item():.4f} "
                  f"| train_acc {tr_acc:.3f} | test_acc {te_acc:.3f}")


def main():
    torch.manual_seed(0)
    N, D = 16, 32
    X_tr, y_tr = make_data(512, N, D)
    X_te, y_te = make_data(256, N, D)

    mixer = MixerClassifier(N, D, h_tok=24, h_ch=64, n_blocks=2)
    gmlp = GMLPClassifier(N, D, d_ff=64, n_blocks=2)

    train(mixer, "MixerClassifier", X_tr, y_tr, X_te, y_te)
    train(gmlp, "GMLPClassifier", X_tr, y_tr, X_te, y_te)


if __name__ == "__main__":
    main()
