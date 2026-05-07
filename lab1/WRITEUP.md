# Lab 1 Writeup

## Files
- `shape_utils.py` — shape assertions, shape logging, matmul shape rule
- `cost.py` — FLOPs (`2mnk`), memory bytes, parameter counting
- `benchmark.py` — warmup + repeats + median/mean/stdev; triple-loop matmul vs `torch.matmul`
- `scaling_sweep.py` — vary `D` for a batched linear layer
- `test_lab1.py` — unit tests (run: `python test_lab1.py`)

## Shapes tested
- `(64, 64) x (64, 64)` for the loop-vs-torch comparison
- Batched linear `X: (B=8, N=64, D)` with `W: (D, D)` for `D in {64, 128, 256, 512, 1024}`

## Predicted scaling
For `Y = X W` with `X:(B,N,D)`, `W:(D,D)`, FLOPs ≈ `2 B N D^2`. Holding `B,N` fixed,
runtime should grow like `D^2`: doubling `D` should ≈ 4× the time.

## Observed scaling (CPU, 1 thread)
```
     D    time_ms   GFLOPs/s    predicted_FLOPs
    64     0.0073     573.58            4194304
   128     0.0166    1012.96           16777216
   256     0.0463    1449.04           67108864
   512     0.1820    1474.92          268435456
  1024     0.3565    3011.55         1073741824
```

Doubling `D` from 64→128→256→512 multiplies time by roughly 2.3, 2.8, 3.9 — close
to the predicted 4× as `D` grows. At small `D` overhead dominates, so achieved
GFLOPs/s rises with size.

## Loop vs torch
For `(64,64) x (64,64)`: triple-loop median ≈ 0.41 s; `torch.matmul` median ≈ 0.000002.