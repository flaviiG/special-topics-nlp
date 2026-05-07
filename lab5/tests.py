import torch

from mamba_lite import MambaLiteBlock

def test_shape():
    B, T, D = 4, 16, 32
    block = MambaLiteBlock(d_model=D)
    x = torch.randn(B, T, D)
    y = block(x)
    assert y.shape == x.shape, f"MambaLiteBlock changed shape: {y.shape}"
    print("MambaLiteBlock shape preserved: [B, T, D] =", tuple(y.shape))

def causal_leak(block, B, T, D):
    """Largest |d output[:, t, :] / d input[:, t', :]| for any t' > t.
       For a truly causal block this should be 0 (within float noise)."""
    x = torch.randn(B, T, D, requires_grad=True)
    y = block(x)
    leak = 0.0
    for t in range(T - 1):
        x.grad = None
        y[:, t, :].sum().backward(retain_graph=True)
        future = x.grad[:, t + 1:, :].abs().max().item()
        leak = max(leak, future)
    return leak

def test_causal():
    B, T, D = 2, 8, 16
    block = MambaLiteBlock(d_model=D)
    block.eval()
    leak = causal_leak(block, B, T, D)

    assert leak < 1e-6, f"Causal MambaLiteBlock leaks: {leak}"
    print(f"Causal MambaLiteBlock leak = {leak:.2e}  (expect ~0)")


if __name__ == "__main__":
    torch.manual_seed(0)
    test_shape()
    test_causal()
    print("\nAll tests passed.")
