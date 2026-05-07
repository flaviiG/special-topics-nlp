import time
import statistics
import torch


def benchmark(fn, warmup=3, repeats=10):
    # Warmup runs to stabilize cache / threads
    for _ in range(warmup):
        fn()

    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        t1 = time.perf_counter()
        times.append(t1 - t0)

    return {
        "median": statistics.median(times),
        "mean": statistics.mean(times),
        "min": min(times),
        "max": max(times),
        "stdev": statistics.stdev(times) if len(times) > 1 else 0.0,
    }


def loop_matmul(A, B):
    # Triple-loop matmul for comparison vs torch.matmul
    m, k = A.shape
    k2, n = B.shape
    assert k == k2
    C = torch.zeros(m, n, dtype=A.dtype)
    for i in range(m):
        for j in range(n):
            s = 0.0
            for p in range(k):
                s += A[i, p].item() * B[p, j].item()
            C[i, j] = s
    return C


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.manual_seed(0)

    m, k, n = 64, 64, 64
    A = torch.randn(m, k)
    B = torch.randn(k, n)

    with torch.no_grad():
        loop_stats = benchmark(lambda: loop_matmul(A, B), warmup=3, repeats=20)
        torch_stats = benchmark(lambda: torch.matmul(A, B), warmup=3, repeats=20)

    print(f"shapes: ({m},{k}) x ({k},{n})")
    print(f"loop  median: {loop_stats['median']:.6f} s")
    print(f"torch median: {torch_stats['median']:.6f} s")
    print(f"speedup: {loop_stats['median'] / torch_stats['median']:.1f}x")
