import time
import statistics

import torch

from attention import TransformerBlock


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
    B, C, n_head = 4, 64, 4
    Ts = [32, 64, 128]
    block_size = max(Ts)

    print(f"{'T':>6} {'block_ms':>12}")
    print("-" * 20)
    for T in Ts:
        x = torch.randn(B, T, C)
        block = TransformerBlock(n_embd=C, n_head=n_head, block_size=block_size)
        t_ms = time_forward(block, x)
        print(f"{T:>6} {t_ms:>12.3f}")


if __name__ == "__main__":
    main()
