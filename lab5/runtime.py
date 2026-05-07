import time
import statistics

import torch

from mamba_lite import MambaLiteBlock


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
    Ts = [32, 64, 128]

    print(f"{'T':>6} {'mamba_lite_ms':>16}")
    print("-" * 24)
    for T in Ts:
        x = torch.randn(B, T, D)
        block = MambaLiteBlock(d_model=D)
        t_ms = time_forward(block, x)
        print(f"{T:>6} {t_ms:>16.3f}")


if __name__ == "__main__":
    main()
