# Experiments on the RTX 5050 Laptop GPU

Measured 14 December 2026 on Ubuntu 24.04 under WSL2, Python 3.12.3, PyTorch 2.9.1+cu128, Triton 3.5.1, nvcc 12.8.93, Windows driver 621.40. All records are hardware executions. Read the [environment inventory](../results/environment.txt) and per-job before/after telemetry. The GPU drove a display. No clock, power or voltage overrides. Check the [method](BENCHMARK_METHODOLOGY.md) before comparing samples.

## Follow-up qualification

The [December audit](AUDIT.md) supersedes the original instrumentation and live model findings. It includes two strict comparisons at different batch sizes and a cross-process projection on new inputs. The original study below used an earlier host timer and observable checks. Preserve it for historical comparison.

## Original design and provenance

* The [evaluation plan](../benchmarks/evaluation.json) is synthetic and includes eleven operation families, four shape comparisons, five search policies, two pruning settings, one transfer trial and its holdout, two external submissions and an integrated projection. Several jobs exercise the same configuration. These are engineering case studies.
* The [first run](../results/initial/first.txt) exposed two baseline layout failures. Fixed before the published matrix. The release source for the study is 25fb39f. A missing trust switch halted the driver before job 25. Jobs 25–27 ran in a fresh process. No earlier trials were discarded from the corrected matrix. The current driver checks trust before any job.
* Each row links to its [raw evidence](../results/study/README.md). Inspect trial status, diagnostic policy, resource metadata, error metrics and ordered samples. GPU event and wall times are noisy and can differ on WSL2. No measured row is a production trace.
* A separate negative-control experiment uses 31×257 stride-two CUDA inputs. One random allclose comparison caught an incomplete result but missed a tiny-value shortcut, destructive input mutation and a guard write. The full harness caught all four and accepted the legitimate control. The guard write stayed inside an intentionally larger allocation. This constructed challenge cannot estimate prevalence. See [mutation results](../results/mutations.json).
* [Calibration](../results/calibration.json) used two 64 MiB buffers and a one-element Triton store. Median effective copy throughput was 333.48 GB/s counting read and write. Median store interval was 27.77 µs with MAD 6.23 µs. Neither measures a physical peak. Logical bytes divided by microseconds can exceed that throughput in cache-resident tests.

## Research questions at first publication

| Question | Observed evidence | What remains open |
|---|---|---|
| Can proposed orders outperform deterministic search? | Grid, seeded random, analytical, halving and a replay list each tested two candidates on 256×1024 RMSNorm. All selected eager. | Screening changes sample cost. No live-model comparison or equal wall-time conclusion. |
| Do stronger checks matter? | 4/4 vs 1/4 crafted defects detected. | Natural defect prevalence and unobservable hazards. |
| Do shapes change the winner? | Best candidate wall medians on M=1,128,1024 chose 2,8,4 warps. | All four RMSNorm rows retained eager. No general mapping observed. |
| Does pruning save time? | On add 128×33, 5 trials instead of 18. Elapsed 2.94 vs 2.61 seconds. | Fewer trials did not reduce this run's elapsed time. Warm caches and the order confound attribution. |
| Does transfer work? | A 4-warp suggestion from M=1024 remained correct at M=777. The four-way holdout's fastest candidate by wall time used 2 warps. | Revalidation matters. Neither displaced eager. |
| Does shape-aware routing help? | Across four RMSNorm rows the best single configuration averaged 35.09 µs. Per-row minimum averaged 34.10 µs. | Optimistic same-sample numbers omit routing. No demonstrated general gain. |
| Do operator gains survive a graph? | See the projection experiment below. | No accepted graph speedup. |
| What was covered? | At least one verified candidate in 27/27 planned jobs under observable checks. 83 trials verified and 13 pruned. | Strict safety, real production weighting, cross-GPU generalization and training remain unverified. |

## Original dispatch experiment

The fitted workload was FP32 residual RMS normalization of two 2048×2048 inputs. The validation graph uses seed 142 and adds a 2048×128 projection. It includes dispatch inside each timed call. Independent FP64 reference rounds the normalization output to its contract dtype before the projection.

| Revision | Operator eager / selected µs | Graph eager / routed / Inductor µs | Result |
|---|---|---|---|
| [b2720c3](../results/before/graph.json) | 182.66 / 108.72 | 339.62 / 2323.16 / 358.25 | Severe metadata overhead |
| [29eeb6d](../results/after/graph.json) | 221.19 / 129.53 | 374.92 / 334.54 / 329.34 | File access removed from hits, graph gate failed |
| [25fb39f](../results/study/projection/graph.json) | 207.59 / 127.63 | 338.10 / 298.57 / 290.83 | Four-warps chosen. Graph gate failed |

These are different runs. Exposure to changing clocks and launch interference means that differences across revisions cannot all be attributed to code changes. The final selected program reported 39 registers, 16 bytes shared and zero spills. The graph maximum absolute error was 1.745e-6. MADs of 16.57 and 30.87 µs for eager and routed event samples alone prevent a win. The [operator](../results/study/projection/record.json) and [graph](../results/study/projection/graph.json) have distinct decisions.

## Fresh-input comparison of routing and a fixed kernel

The [release evaluation](../results/audit/evaluation/README.md) makes it possible to test the routing question directly. [The study script](../experiments/route_study.py) fits a single verified RMSNorm configuration to rows 1, 128, 1024 and 4096, all width 1024. Minimum mean wall time chose four warps. The same four runs train the exact dispatcher. The 777-row record is read only after fitting, to confirm eligibility of the fixed choice. It never goes into the dispatch cache. Each shape gets a fresh input and all three methods are checked against the FP64 reference.

The measurement unit is an entire five-call sequence. Each of 31 paired rounds averages 60 sequences. The [raw samples and route decisions](../results/audit/route-study.json) include the held-out eager fallback. Only 4096 rows used a specialized eight-warp route. The other three known shapes retained eager. Eager took **134.21 µs**, fixed took **180.40 µs** and routing took **396.59 µs** by median synchronized wall time. The dispatcher failed both comparisons. Python validation, lookup and fallback work are included. These samples cannot isolate each cost. The small savings from picking the best kernel per row in the fitting data did not transfer to a faster sequence. For this mix use eager directly. Equal weighting is a controlled test, with no production frequency assumption.
