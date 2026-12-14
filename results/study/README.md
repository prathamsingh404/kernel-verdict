# GPU study

All median intervals in µs. Best candidate uses wall median among finalists. Selected compares to eager using both clocks. Jobs include repeated shapes. External submissions are evaluation-only.

| Job | Workload | Verified / tried | Best candidate | Eager GPU | Best GPU | Eager wall | Best wall | Selected |
|---|---|---:|---|---:|---:|---:|---:|---|
| [add](add/record.json) | add 97×257 fp32 dense | 2/2 | triton-128-4-1 | 17.66 | 41.90 | 17.15 | 39.86 | eager |
| [silu](silu/record.json) | silu 97×257 fp16 offset | 2/2 | triton-128-4-1 | 24.60 | 42.72 | 24.31 | 40.94 | eager |
| [fma](fma/record.json) | fma 97×257 bf16 transpose | 2/2 | triton-128-4-1 | 47.27 | 52.51 | 44.78 | 50.05 | eager |
| [rmsnorm](rmsnorm/record.json) | rmsnorm 97×257 fp32 stride | 2/2 | triton-512-2-1 | 81.50 | 39.93 | 76.83 | 38.15 | eager |
| [layernorm](layernorm/record.json) | layernorm 97×257 fp16 dense | 2/2 | triton-512-2-1 | 42.84 | 38.04 | 40.69 | 36.44 | eager |
| [softmax](softmax/record.json) | softmax 97×257 bf16 offset | 2/2 | triton-512-2-1 | 26.04 | 50.83 | 25.33 | 50.47 | eager |
| [swiglu](swiglu/record.json) | swiglu 97×257 fp32 transpose | 2/2 | triton-128-4-1 | 73.28 | 47.41 | 69.33 | 45.17 | eager |
| [rope](rope/record.json) | rope 97×258 fp16 stride | 2/2 | triton-128-4-1 | 212.67 | 45.31 | 198.81 | 43.49 | eager |
| [sum](sum/record.json) | sum 97×257 bf16 dense | 2/2 | triton-512-4-1 | 20.92 | 38.20 | 20.39 | 36.43 | eager |
| [matmul](matmul/record.json) | matmul 97×257 fp32 offset | 2/2 | triton-32-4-3 | 41.56 | 33.02 | 39.79 | 32.01 | eager |
| [residual_rms](residual_rms/record.json) | residual_rms 97×257 fp16 transpose | 2/2 | triton-512-2-1 | 121.63 | 33.30 | 114.90 | 32.01 | eager |
| [shape-1](shape-1/record.json) | rmsnorm 1×1024 fp32 dense | 4/4 | triton-1024-2-1 | 21.66 | 27.39 | 21.16 | 26.30 | eager |
| [shape-128](shape-128/record.json) | rmsnorm 128×1024 fp32 dense | 4/4 | triton-1024-8-1 | 35.97 | 33.56 | 34.85 | 32.20 | eager |
| [shape-1024](shape-1024/record.json) | rmsnorm 1024×1024 fp32 dense | 4/4 | triton-1024-4-1 | 30.11 | 38.92 | 29.59 | 39.05 | eager |
| [shape-4096](shape-4096/record.json) | rmsnorm 4096×1024 fp32 dense | 4/4 | triton-1024-1-1 | 40.47 | 40.43 | 38.90 | 38.86 | eager |
| [search-grid](search-grid/record.json) | rmsnorm 256×1024 fp32 dense | 2/2 | triton-1024-4-1 | 20.53 | 28.62 | 20.62 | 27.62 | eager |
| [search-random](search-random/record.json) | rmsnorm 256×1024 fp32 dense | 2/2 | triton-1024-8-1 | 32.07 | 33.78 | 30.87 | 32.80 | eager |
| [search-analytical](search-analytical/record.json) | rmsnorm 256×1024 fp32 dense | 2/2 | triton-1024-4-1 | 29.94 | 38.13 | 28.97 | 37.00 | eager |
| [search-halving](search-halving/record.json) | rmsnorm 256×1024 fp32 dense | 2/2 | triton-1024-2-1 | 41.72 | 50.60 | 41.28 | 48.32 | eager |
| [search-replay](search-replay/record.json) | rmsnorm 256×1024 fp32 dense | 2/2 | triton-1024-2-1 | 34.24 | 48.01 | 33.53 | 46.09 | eager |
| [prune-true](prune-true/record.json) | add 128×33 fp32 dense | 5/5 | triton-128-2-1 | 36.75 | 64.97 | 35.97 | 62.85 | eager |
| [prune-false](prune-false/record.json) | add 128×33 fp32 dense | 18/18 | cuda-256-8-1 | 18.09 | 29.05 | 18.08 | 28.34 | eager |
| [transfer](transfer/record.json) | rmsnorm 777×1024 fp32 dense | 1/1 | triton-1024-4-1 | 21.13 | 29.97 | 20.99 | 32.94 | eager |
| [holdout](holdout/record.json) | rmsnorm 777×1024 fp32 dense | 4/4 | triton-1024-2-1 | 22.85 | 29.63 | 21.32 | 27.64 | eager |
| [submitted](submitted/record.json) | add 128×1024 fp32 dense | 2/2 | triton-256-4-1 | 22.14 | 42.53 | 20.77 | 39.13 | eager |
| [cuda](cuda/record.json) | add 128×1024 fp32 dense | 2/2 | cuda-128-4-1 | 18.17 | 28.33 | 17.98 | 26.17 | eager |
| [projection](projection/record.json) | residual_rms 2048×2048 fp32 dense | 3/3 | triton-2048-4-1 | 207.59 | 127.63 | 189.20 | 118.50 | triton-2048-4-1 |

At least one verified candidate in 27/27 jobs. 83/83 tested configurations passed the requested checks. 13 configurations pruned. The eager gate promoted a built-in candidate in 1 job(s). Counts include repeated trials and exclude pruned configurations from the tested denominator.

## Shape sensitivity

Across 4 RMSNorm rows the best fixed configuration was triton-1024-8-1 at 35.09 µs mean wall time. Selecting the fastest observed candidate per row gives 34.10 µs before routing overhead. This optimistic comparison reuses tuning data and does not establish a dispatch gain.
