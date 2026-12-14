# GPU study

All median intervals in µs. Best candidate uses wall median among finalists. Selected compares to eager using both clocks. Jobs include repeated shapes. External submissions are evaluation-only.

| Job | Workload | Verified / tried | Best candidate | Eager GPU | Best GPU | Eager wall | Best wall | Selected |
|---|---|---:|---|---:|---:|---:|---:|---|
| [add](add/record.json) | add 97×257 fp32 dense | 1/1 | triton-128-4-1 | 16.85 | 64.04 | 17.68 | 65.06 | eager |
| [silu](silu/record.json) | silu 97×257 fp16 offset | 1/1 | triton-128-4-1 | 20.93 | 62.97 | 21.92 | 64.00 | eager |
| [fma](fma/record.json) | fma 97×257 bf16 transpose | 1/1 | triton-128-4-1 | 48.21 | 58.89 | 49.23 | 60.16 | eager |
| [rmsnorm](rmsnorm/record.json) | rmsnorm 97×257 fp32 stride | 1/1 | triton-512-4-1 | 60.85 | 36.21 | 61.88 | 37.29 | eager |
| [layernorm](layernorm/record.json) | layernorm 97×257 fp16 dense | 1/1 | triton-512-4-1 | 51.51 | 36.33 | 52.45 | 37.25 | eager |
| [softmax](softmax/record.json) | softmax 97×257 bf16 offset | 1/1 | triton-512-4-1 | 17.99 | 47.42 | 18.75 | 51.61 | eager |
| [swiglu](swiglu/record.json) | swiglu 97×257 fp32 transpose | 1/1 | triton-128-4-1 | 90.25 | 52.99 | 91.16 | 54.79 | eager |
| [rope](rope/record.json) | rope 97×258 fp16 stride | 1/1 | triton-128-4-1 | 374.79 | 98.01 | 376.98 | 99.51 | eager |
| [sum](sum/record.json) | sum 97×257 bf16 dense | 1/1 | triton-512-4-1 | 21.76 | 52.99 | 25.28 | 54.39 | eager |
| [matmul](matmul/record.json) | matmul 97×257 fp32 offset | 1/1 | triton-32-4-2 | 37.95 | 46.66 | 39.58 | 47.54 | eager |
| [residual_rms](residual_rms/record.json) | residual_rms 97×257 fp16 transpose | 1/1 | triton-512-4-1 | 155.57 | 42.60 | 156.19 | 43.42 | eager |
| [cuda-built-in](cuda-built-in/record.json) | add 43×259 fp32 offset | 1/1 | cuda-128-4-1 | 15.28 | 26.47 | 15.98 | 27.15 | eager |
| [submitted](submitted/record.json) | add 128×1024 fp32 dense | 1/1 | triton-128-4-1 | 27.93 | 35.44 | 28.67 | 36.32 | eager |
| [cuda](cuda/record.json) | add 128×1024 fp32 dense | 1/1 | cuda-128-4-1 | 23.13 | 26.29 | 24.94 | 27.58 | eager |

At least one verified candidate in 14/14 jobs. 14/14 tested configurations passed the requested checks. 0 configurations pruned. The number of built-in promotions was 0. Counts include repeated trials and exclude pruned configurations from the tested denominator.
