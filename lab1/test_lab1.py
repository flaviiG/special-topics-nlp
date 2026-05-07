import torch
from shape_utils import assert_shape, matmul_output_shape
from cost import (
    matmul_flops,
    batched_matmul_flops,
    tensor_memory_bytes,
    linear_layer_params,
)
from benchmark import benchmark, loop_matmul


def test_assert_shape_ok():
    x = torch.zeros(2, 3, 4)
    assert_shape(x, (2, 3, 4))


def test_assert_shape_fails():
    x = torch.zeros(2, 3, 4)
    try:
        assert_shape(x, (2, 3, 5))
    except AssertionError:
        return
    raise AssertionError("expected mismatch error")


def test_matmul_output_shape():
    assert matmul_output_shape((2, 3, 4), (4, 5)) == (2, 3, 5)
    assert matmul_output_shape((4, 5), (5, 6)) == (4, 6)


def test_matmul_flops():
    # (4,5)(5,6) -> 2*4*6*5 = 240
    assert matmul_flops(4, 5, 6) == 240


def test_batched_matmul_flops():
    # B=2, N=3, Din=4, Dout=5 -> 2*2*3*4*5 = 240
    assert batched_matmul_flops(2, 3, 4, 5) == 240


def test_tensor_memory_bytes():
    assert tensor_memory_bytes((10, 10), "float32") == 400
    assert tensor_memory_bytes((10, 10), "float16") == 200


def test_linear_layer_params():
    # Slide 17 example: 4 -> 5 gives 25
    assert linear_layer_params(4, 5) == 25


def test_loop_vs_torch_matches():
    torch.manual_seed(0)
    A = torch.randn(8, 6)
    B = torch.randn(6, 7)
    C_loop = loop_matmul(A, B)
    C_torch = torch.matmul(A, B)
    assert torch.allclose(C_loop, C_torch, atol=1e-5)


def test_benchmark_returns_stats():
    stats = benchmark(lambda: 1 + 1, warmup=1, repeats=3)
    for key in ("median", "mean", "min", "max", "stdev"):
        assert key in stats


if __name__ == "__main__":
    tests = [v for k, v in globals().items() if k.startswith("test_")]
    for t in tests:
        t()
        print(f"ok: {t.__name__}")
    print(f"\n{len(tests)} tests passed")
