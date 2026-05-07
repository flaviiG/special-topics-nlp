# Lab 3 Writeup — Token Mixing without Attention

## Files
- `mixer.py` — `MixerBlock`: LN → `token_mlp` (mix positions) → +,  LN → `channel_mlp` (mix features) → +
- `gmlp.py` — `GMLPBlock`: LN → up-proj → GELU → spatial gate (`Linear(N,N)` on half) → down-proj → +
- `tests.py` — shape preservation + causal leak test
- `runtime.py` — forward-time table vs sequence length N
- `train.py` — both blocks trained on a small synthetic classification task

Run everything (after `python -m venv .venv && .venv/bin/pip install torch numpy`):
```
.venv/bin/python tests.py
.venv/bin/python runtime.py
.venv/bin/python train.py
```

## Required checks

### Shape preservation
Both blocks map `[B, N, D] -> [B, N, D]`. Verified for `[4, 16, 32]`.

### Causal leak test
For each output position `t`, we backprop `y[:, t, :].sum()` and look at the
gradient at input positions `t' > t`. A causal block should give exactly zero
there. Implementation: lower-triangular mask on the sequence-axis weight
matrices (slide 17). `MixerBlock(causal=True)` uses `H_tok = N` so the mask
shape matches both linears.

```
Causal MixerBlock leak = 0.00e+00
Causal GMLPBlock  leak = 0.00e+00
Non-causal Mixer leak  = 1.61e-01     (sanity: must be non-zero)
Non-causal gMLP  leak  = 6.01e-02
```

## Scaling table (forward time vs N)

`B=4`, `D=64`, `H_tok=N`, `H_ch=128`, `D_ff=128`. Median of 20 runs, CPU.

```
     N   mixer_ms    gmlp_ms
----------------------------
    16      0.157      0.091
    32      0.171      0.111
    64      0.234      0.143
   128      0.342      0.227
   256      0.592      0.426
   512      0.845      0.534
```

Both grow with `N`, as predicted on slide 18: `token_mlp` and the spatial gate
both apply linear maps along the length-`N` axis, and that work scales with
`N`. Mixer is consistently slower than gMLP because Mixer applies *two* token
linears (`Linear(N, H_tok)` then `Linear(H_tok, N)`), while gMLP only has one
`Linear(N, N)` inside the gate.

## Training evidence

Toy task: `x ∈ R^{B×N×D}` random Gaussian, label = 1 iff `sum_n x[b, n, 0] > 0`.
The label depends on a sum over positions, so token mixing is required. Each
classifier stacks 2 blocks then mean-pools and applies a linear head.

```
MixerClassifier:  train_acc 1.000  test_acc 0.863  (epoch 200)
GMLPClassifier :  train_acc 1.000  test_acc 0.770  (epoch 200)
```

Random baseline is ~0.50, so both blocks clearly learn the cross-position
signal.
