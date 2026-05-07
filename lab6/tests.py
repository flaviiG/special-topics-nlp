import torch

from attention import CausalSelfAttention, TransformerBlock


def test_shape():
    B, T, C = 2, 16, 32
    n_head, block_size = 4, 64
    block = TransformerBlock(n_embd=C, n_head=n_head, block_size=block_size)
    x = torch.randn(B, T, C)
    y = block(x)
    assert y.shape == x.shape, f"TransformerBlock changed shape: {y.shape}"
    print("TransformerBlock shape preserved: [B, T, C] =", tuple(y.shape))


def causal_leak(block, B, T, C):
    """Largest |d output[:, t, :] / d input[:, t', :]| for any t' > t.
       For a truly causal block this should be 0 (within float noise)."""
    x = torch.randn(B, T, C, requires_grad=True)
    y = block(x)
    leak = 0.0
    for t in range(T - 1):
        x.grad = None
        y[:, t, :].sum().backward(retain_graph=True)
        future = x.grad[:, t + 1:, :].abs().max().item()
        leak = max(leak, future)
    return leak


def test_causal_attention():
    B, T, C = 2, 8, 16
    n_head, block_size = 4, 16
    attn = CausalSelfAttention(n_embd=C, n_head=n_head, block_size=block_size)
    attn.eval()
    leak = causal_leak(attn, B, T, C)
    assert leak < 1e-6, f"CausalSelfAttention leaks: {leak}"
    print(f"CausalSelfAttention leak = {leak:.2e}  (expect ~0)")


def test_causal_block():
    B, T, C = 2, 8, 16
    n_head, block_size = 4, 16
    block = TransformerBlock(n_embd=C, n_head=n_head, block_size=block_size)
    block.eval()
    leak = causal_leak(block, B, T, C)
    assert leak < 1e-6, f"TransformerBlock leaks: {leak}"
    print(f"TransformerBlock      leak = {leak:.2e}  (expect ~0)")


def test_determinism():
    """Same seed + dropout=0 -> identical outputs across runs."""
    B, T, C = 2, 8, 16
    n_head, block_size = 4, 16

    def run():
        torch.manual_seed(42)
        block = TransformerBlock(n_embd=C, n_head=n_head, block_size=block_size,
                                 dropout=0.0)
        block.eval()
        x = torch.randn(B, T, C)
        with torch.no_grad():
            return block(x)

    y1 = run()
    y2 = run()
    diff = (y1 - y2).abs().max().item()
    assert diff == 0.0, f"Not deterministic: max diff = {diff}"
    print(f"Determinism check: max diff = {diff}")


if __name__ == "__main__":
    torch.manual_seed(0)
    test_shape()
    test_causal_attention()
    test_causal_block()
    test_determinism()
    print("\nAll tests passed.")
