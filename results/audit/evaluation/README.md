# GPU study

All median intervals in µs. Best candidate uses wall median among finalists. Selected compares to eager using both clocks. Jobs include repeated shapes. External submissions are evaluation-only.

| Job | Workload | Verified / tried | Best candidate | Eager GPU | Best GPU | Eager wall | Best wall | Selected |
|---|---|---:|---|---:|---:|---:|---:|---|
| [add](add/record.json) | add 97×257 fp32 dense | 2/2 | triton-128-4-1 | 21.04 | 31.43 | 21.88 | 32.22 | eager |
| [silu](silu/record.json) | silu 97×257 fp16 offset | 2/2 | triton-128-4-1 | 24.44 | 33.03 | 25.39 | 33.99 | eager |
| [fma](fma/record.json) | fma 97×257 bf16 transpose | 2/2 | triton-128-4-1 | 33.85 | 31.81 | 34.95 | 32.62 | eager |
| [rmsnorm](rmsnorm/record.json) | rmsnorm 97×257 fp32 stride | 2/2 | triton-512-2-1 | 49.94 | 29.16 | 54.47 | 29.98 | eager |
| [layernorm](layernorm/record.json) | layernorm 97×257 fp16 dense | 2/2 | triton-512-4-1 | 28.19 | 29.68 | 29.23 | 30.42 | eager |
| [softmax](softmax/record.json) | softmax 97×257 bf16 offset | 2/2 | triton-512-2-1 | 16.10 | 25.91 | 16.89 | 26.66 | eager |
| [swiglu](swiglu/record.json) | swiglu 97×257 fp32 transpose | 2/2 | triton-256-4-1 | 42.56 | 29.24 | 44.00 | 30.09 | eager |
| [rope](rope/record.json) | rope 97×258 fp16 stride | 2/2 | triton-256-4-1 | 264.67 | 40.96 | 269.18 | 41.92 | eager |
| [sum](sum/record.json) | sum 97×257 bf16 dense | 2/2 | triton-512-2-1 | 30.01 | 64.94 | 31.92 | 66.51 | eager |
| [matmul](matmul/record.json) | matmul 97×257 fp32 offset | 2/2 | triton-32-4-3 | 38.92 | 50.36 | 39.77 | 51.13 | eager |
| [residual_rms](residual_rms/record.json) | residual_rms 97×257 fp16 transpose | 2/2 | triton-512-2-1 | 121.84 | 30.65 | 123.66 | 31.74 | eager |
| [shape-1](shape-1/record.json) | rmsnorm 1×1024 fp32 dense | 4/4 | triton-1024-4-1 | 29.70 | 24.84 | 30.44 | 25.53 | eager |
| [shape-128](shape-128/record.json) | rmsnorm 128×1024 fp32 dense | 4/4 | triton-1024-1-1 | 25.51 | 26.95 | 26.09 | 27.67 | eager |
| [shape-1024](shape-1024/record.json) | rmsnorm 1024×1024 fp32 dense | 4/4 | triton-1024-4-1 | 24.37 | 27.37 | 25.41 | 28.13 | eager |
| [shape-4096](shape-4096/record.json) | rmsnorm 4096×1024 fp32 dense | 4/4 | triton-1024-8-1 | 42.82 | 33.85 | 44.45 | 34.86 | triton-1024-8-1 |
| [search-grid](search-grid/record.json) | rmsnorm 256×1024 fp32 dense | 2/2 | triton-1024-2-1 | 25.34 | 27.53 | 26.32 | 28.83 | eager |
| [search-random](search-random/record.json) | rmsnorm 256×1024 fp32 dense | 2/2 | triton-1024-2-1 | 25.21 | 32.46 | 26.02 | 33.75 | eager |
| [search-analytical](search-analytical/record.json) | rmsnorm 256×1024 fp32 dense | 2/2 | triton-1024-2-1 | 26.20 | 28.29 | 28.82 | 29.80 | eager |
| [search-halving](search-halving/record.json) | rmsnorm 256×1024 fp32 dense | 2/2 | triton-1024-4-1 | 25.85 | 32.71 | 26.39 | 33.98 | eager |
| [search-replay](search-replay/record.json) | rmsnorm 256×1024 fp32 dense | 2/2 | triton-1024-2-1 | 36.07 | 29.98 | 37.25 | 30.76 | eager |
| [prune-true](prune-true/record.json) | add 128×33 fp32 dense | 5/5 | cuda-128-4-1 | 22.16 | 28.11 | 23.42 | 30.47 | eager |
| [prune-false](prune-false/record.json) | add 128×33 fp32 dense | 18/18 | cuda-128-4-1 | 19.92 | 27.01 | 20.76 | 27.74 | eager |
| [transfer](transfer/record.json) | rmsnorm 777×1024 fp32 dense | 1/1 | triton-1024-4-1 | 20.41 | 31.37 | 21.56 | 32.35 | eager |
| [holdout](holdout/record.json) | rmsnorm 777×1024 fp32 dense | 4/4 | triton-1024-2-1 | 19.98 | 24.45 | 20.80 | 25.45 | eager |
| [submitted](submitted/record.json) | add 128×1024 fp32 dense | 2/2 | triton-256-4-1 | 15.92 | 28.50 | 16.75 | 29.52 | eager |
| [cuda](cuda/record.json) | add 128×1024 fp32 dense | 2/2 | cuda-128-4-1 | 28.13 | 26.29 | 29.04 | 27.10 | eager |
| [projection](projection/record.json) | residual_rms 2048×2048 fp32 dense | 3/3 | triton-2048-2-1 | 185.05 | 109.18 | 189.55 | 112.15 | triton-2048-2-1 |

At least one verified candidate in 27/27 jobs. 83/83 tested configurations passed the requested checks. 13 configurations pruned. The number of built-in promotions was 2. Counts include repeated trials and exclude pruned configurations from the tested denominator.

## Shape sensitivity

Across 4 RMSNorm rows the best fixed configuration was triton-1024-4-1 at 30.16 µs mean wall time. Selecting the fastest observed candidate per row gives 29.05 µs before routing overhead. This optimistic comparison reuses tuning data and does not establish a dispatch gain.
