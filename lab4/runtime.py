import time
import statistics

import torch

from mixer import MixerBlock
from gmlp import GMLPBlock


def time_forward(block, x, repeats=20, warmup=3):
    """Median forward time in milliseconds."""
    block.eval()
    with torch.no_grad():
        for _ in range(warmup):
            block(x)
        times = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            block(x)
            times.append((time.perf_counter() - t0) * 1000.0)
    return statistics.median(times)


def main():
    torch.manual_seed(0)
    B, D = 4, 64
    Ns = [16, 32, 64, 128, 256, 512]

    print(f"{'N':>6} {'mixer_ms':>10} {'gmlp_ms':>10}")
    print("-" * 28)
    for N in Ns:
        x = torch.randn(B, N, D)
        mixer = MixerBlock(n_tokens=N, d_features=D, h_tok=N, h_ch=128)
        gmlp = GMLPBlock(n_tokens=N, d_features=D, d_ff=128)
        t_mix = time_forward(mixer, x)
        t_g = time_forward(gmlp, x)
        print(f"{N:>6} {t_mix:>10.3f} {t_g:>10.3f}")


if __name__ == "__main__":
    main()
