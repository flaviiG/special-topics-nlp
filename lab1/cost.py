DTYPE_BYTES = {
    "float16": 2,
    "bfloat16": 2,
    "float32": 4,
    "float64": 8,
}


def matmul_flops(m, k, n):
    # 1 multiply + 1 add per inner term, m*n outputs
    return 2 * m * n * k


def batched_matmul_flops(B, N, D_in, D_out):
    # X: (B, N, D_in), W: (D_in, D_out)
    return 2 * B * N * D_in * D_out


def tensor_memory_bytes(shape, dtype="float32"):
    n = 1
    for s in shape:
        n *= s
    return n * DTYPE_BYTES[dtype]


def linear_layer_params(D_in, D_out, with_bias=True):
    return D_in * D_out + (D_out if with_bias else 0)
