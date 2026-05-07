import torch
from benchmark import benchmark
from cost import batched_matmul_flops


def run_sweep():
    torch.set_num_threads(1)
    torch.manual_seed(0)

    B, N = 8, 64
    D_list = [64, 128, 256, 512, 1024]

    print(f"Sweep over D with B={B}, N={N}")
    print(f"{'D':>6} {'time_ms':>10} {'GFLOPs/s':>10} {'predicted_FLOPs':>18}")

    for D in D_list:
        X = torch.randn(B, N, D)
        W = torch.randn(D, D)
        with torch.no_grad():
            stats = benchmark(lambda: torch.matmul(X, W), warmup=3, repeats=20)
        flops = batched_matmul_flops(B, N, D, D)
        gflops_per_s = flops / stats["median"] / 1e9
        print(f"{D:>6} {stats['median']*1000:>10.4f} {gflops_per_s:>10.2f} {flops:>18}")


if __name__ == "__main__":
    run_sweep()
