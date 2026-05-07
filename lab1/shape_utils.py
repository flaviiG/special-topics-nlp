import torch


def assert_shape(tensor, expected):
    actual = tuple(tensor.shape)
    expected = tuple(expected)
    if actual != expected:
        raise AssertionError(f"shape mismatch: got {actual}, expected {expected}")


def log_shape(name, tensor):
    print(f"{name}: shape={tuple(tensor.shape)}, dtype={tensor.dtype}")


def matmul_output_shape(shape_a, shape_b):
    a = tuple(shape_a)
    b = tuple(shape_b)
    if a[-1] != b[-2]:
        raise ValueError(f"inner dims do not match: {a} x {b}")
    batch = a[:-2] if len(a) > len(b) else b[:-2]
    return batch + (a[-2], b[-1])
