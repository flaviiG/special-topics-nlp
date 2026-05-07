# Lab 5 Writeup — MambaLite

## Files
- `mamba_lite.py` — `scan()` + `MambaLiteBlock`
- `tests.py` — shape + causality checks
- `runtime.py` — runtime table for `T ∈ {32, 64, 128}`

Run:
```
.venv/bin/python tests.py
.venv/bin/python runtime.py
```

## Lab handoff items

### Per-token selective parameter projection
From `z = LN(x)` we project `u, b, c, g, delta_raw` with separate `Linear(D, D)`
layers. Each is `[B, T, D]`. `A_raw` is a single learned vector `[D]`.

### Causal `scan()` loop
Plain `for t in range(T)`:
```
s_t = a_t * s_{t-1} + b_t * u_t
y_t = c_t * s_t
```
Initial state is zero. Step `t` only reads `s_{t-1}` and the current `t`, so
the block is causal by construction.

### MambaLiteBlock with gating + residual
```
o_t = sigmoid(g_t) * y_t
out = x + W_o(stack(o_1, ..., o_T))
```

## Checks

### Shape
`[B, T, D] -> [B, T, D]`, verified for `[4, 16, 32]`.

### Causality
Backprop `y[:, t, :].sum()` and look at gradient at positions `t' > t`:
```
Causal MambaLiteBlock leak = 0.00e+00
```

### Runtime table
`B=4`, `D=64`. Median of 20 forward passes, CPU.
```
     T    mamba_lite_ms
------------------------
    32            0.331
    64            0.511
   128            0.896
```
Roughly linear in `T`
