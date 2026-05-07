import torch

from mixer import MixerBlock
from gmlp import GMLPBlock


def test_shape_mixer():
    B, N, D = 4, 16, 32
    block = MixerBlock(n_tokens=N, d_features=D, h_tok=24, h_ch=64)
    x = torch.randn(B, N, D)
    y = block(x)
    assert y.shape == x.shape, f"MixerBlock changed shape: {y.shape}"
    print("MixerBlock shape preserved: [B, N, D] =", tuple(y.shape))


def test_shape_gmlp():
    B, N, D = 4, 16, 32
    block = GMLPBlock(n_tokens=N, d_features=D, d_ff=64)
    x = torch.randn(B, N, D)
    y = block(x)
    assert y.shape == x.shape, f"GMLPBlock changed shape: {y.shape}"
    print("GMLPBlock  shape preserved: [B, N, D] =", tuple(y.shape))


def causal_leak(block, B, N, D):
    x = torch.randn(B, N, D, requires_grad=True)
    y = block(x)
    leak = 0.0
    for t in range(N - 1):
        x.grad = None
        y[:, t, :].sum().backward(retain_graph=True)
        future = x.grad[:, t + 1:, :].abs().max().item()
        leak = max(leak, future)
    return leak


def test_causal_mixer():
    B, N, D = 2, 8, 16
    block = MixerBlock(n_tokens=N, d_features=D, h_tok=N, h_ch=32, causal=True)
    block.eval()
    leak = causal_leak(block, B, N, D)
    assert leak < 1e-6, f"Causal MixerBlock leaks: {leak}"
    print(f"Causal MixerBlock leak = {leak:.2e}  (expect ~0)")


def test_causal_gmlp():
    B, N, D = 2, 8, 16
    block = GMLPBlock(n_tokens=N, d_features=D, d_ff=32, causal=True)
    block.eval()
    leak = causal_leak(block, B, N, D)
    assert leak < 1e-6, f"Causal GMLPBlock leaks: {leak}"
    print(f"Causal GMLPBlock  leak = {leak:.2e}  (expect ~0)")


# --- sanity: non-causal versions DO leak (otherwise the test is meaningless) ---

def test_noncausal_does_leak():
    B, N, D = 2, 8, 16
    mixer = MixerBlock(n_tokens=N, d_features=D, h_tok=N, h_ch=32, causal=False)
    gmlp = GMLPBlock(n_tokens=N, d_features=D, d_ff=32, causal=False)
    mixer.eval(); gmlp.eval()
    lm = causal_leak(mixer, B, N, D)
    lg = causal_leak(gmlp, B, N, D)
    assert lm > 1e-3 and lg > 1e-3, \
        f"sanity check failed — non-causal blocks should leak ({lm}, {lg})"
    print(f"Non-causal Mixer leak = {lm:.2e}, gMLP leak = {lg:.2e}  (expect non-zero)")


if __name__ == "__main__":
    torch.manual_seed(0)
    test_shape_mixer()
    test_shape_gmlp()
    test_causal_mixer()
    test_causal_gmlp()
    test_noncausal_does_leak()
    print("\nAll tests passed.")
