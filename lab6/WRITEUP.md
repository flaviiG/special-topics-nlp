# Lab 6 Writeup — Causal Self-Attention + Transformer Block

## Files
- `attention.py` — `CausalSelfAttention`, `MLP`, `TransformerBlock`
- `tests.py` — shape, causality, determinism checks
- `runtime.py` — runtime table for `T ∈ {32, 64, 128}`

Run:
```
.venv/bin/python tests.py
.venv/bin/python runtime.py
```

## Lab handoff items

### `CausalSelfAttention`
Follows the recipe on slide 6:
1. `Q = x @ Wq`, `K = x @ Wk`, `V = x @ Wv`  → `[B, T, C]`
2. Reshape to heads: `[B, T, C]` → `[B, T, n_head, hs]` → `[B, n_head, T, hs]`
3. `scores = Q @ K^T / sqrt(hs)` → `[B, n_head, T, T]`
4. Causal mask: lower-triangular `block_size x block_size` buffer (slide 11),
   sliced to `[T, T]` and used to set future positions to `-inf` before softmax.
5. Stable softmax (slide 8): subtract row max before `exp`.
6. `Yh = A @ V`, transpose + view back to `[B, T, C]`, then output projection `Wo`.

The mask uses `register_buffer`, so it moves with `.to(device)` and is not a
trainable parameter.

### `TransformerBlock` (pre-LN, slide 12)
```
x = x + Attention(LN1(x))
x = x + MLP(LN2(x))
```
`MLP` is `Linear(C → 4C) → GELU → Linear(4C → C) → Dropout`.

## Checks

### Shape
`[B, T, C] → [B, T, C]`, verified for `[2, 16, 32]`.

### Causality
Backprop `y[:, t, :].sum()` and check the gradient at positions `t' > t`:
```
CausalSelfAttention leak = 0.00e+00
TransformerBlock      leak = 0.00e+00
```

### Determinism
Same seed + `dropout=0` → identical outputs:
```
Determinism check: max diff = 0.0
```

## Runtime table
`B=4`, `C=64`, `n_head=4`. Median of 20 forward passes, CPU.
```
     T     block_ms
--------------------
    32        0.388
    64        0.606
   128        0.779
```

For these small `T` and `C=64`, the FFN's `O(B*T*C²)` term still dominates the
attention's `O(B*T²*C)` term, so the scaling looks roughly linear.