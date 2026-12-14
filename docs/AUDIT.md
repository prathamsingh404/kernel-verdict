# KernelVerdict GPU audit · 14 December 2026

**The three original blockers are resolved on the tested RTX 5050 Laptop GPU.** Compute Sanitizer ran on real kernels and detected all four control defects. CUPTI and both Nsight tools returned device evidence. A local LLM selected configurations, released GPU memory and handed off to the same verifier and benchmark used for fixed search.

**Performance is a qualified success.** In the controlled comparison, three of four routed projections beat eager under the original rule. None qualified against TorchInductor at graph level. The two grid searches both found deployable choices. One of the two live searches did. There is no demonstrated advantage to paying the model's extra cost for this small search space.

## What was tested

Ubuntu 24.04 under WSL2, Windows driver 621.40, Python 3.12.3, PyTorch 2.9.1+cu128, CUDA compiler 12.8.93, Triton 3.5.1, SM120 with 20 SMs, one GPU worker, display active. See the [environment](../results/audit/environment.txt), [GPU runbook](GPU_RUNBOOK.md) and [specification traceability](REQUIREMENTS_TRACEABILITY.md). These are synthetic forward computations on one laptop. Airflow, display traffic, compiler caches and dynamic clocks were not held constant across processes.

The paired operator computes FP32 residual addition and RMS normalization on two 2048 × 2048 tensors. The independent graph worker uses new inputs and a 2048 × 128 projection. The candidate budget, shape, dtype, input seeds, strict checks, number of rounds and per-method time limit are matched. Both methods compile two candidates. The model runs first at 60 calls per batch. At 300 calls the grid goes first. The longer series was added after the first live search failed the variability check. Both series are retained. This is an exploratory comparison, with one pair per batch size.

![Measured graph intervals and variability](../results/audit/graph-comparison.svg)

### Operator decisions

CUDA-event medians in microseconds. Candidate columns identify the selected implementation, or the fastest measured candidate if deployment was rejected. The worker interval includes diagnostic processes, model overhead where applicable, compilation, verification, timing and profiling. It excludes the separate graph process.

| Search | Warps tried | Eager | Inductor | Candidate | Qualified against eager | Qualified against Inductor | Worker seconds |
|---|---|---:|---:|---:|---|---|---:|
| [Live, 60](../results/audit/paired/llm/operator/record.json) | 4, 8 | 204.10 | 177.56 | 129.68 | No, kept eager | No | 296.3 |
| [Grid, 60](../results/audit/paired/grid/operator/record.json) | 4, 2 | 216.72 | 175.51 | 135.77 | Yes, 4 warps | No | 276.5 |
| [Grid, 300](../results/audit/long/grid/operator/record.json) | 4, 2 | 217.06 | 150.77 | 136.38 | Yes, 2 warps | No | 268.4 |
| [Live, 300](../results/audit/long/llm/operator/record.json) | 4, 8 | 182.81 | 138.52 | 106.61 | Yes, 8 warps | Yes | 281.4 |

Every tested candidate completed numerical and diagnostic checks. In the 60-call live search, both candidates beat eager by more than 3% in 30 of 31 event pairs. Their event MADs were 15.1% and 14.6% of their respective medians, above the 12% ceiling. The engine correctly retained eager. In the longer live search, four warps measured 106.88 µs and eight measured 106.61 µs. That 0.27 µs difference does not establish that eight warps are superior. Both methods had access to four warps. The eager medians also differed between runs, so comparing 106.61 directly to 136.38 would overstate what the model achieved.

The installed 8.95B Q4_K_M model ran through Ollama 0.40.16 on Windows loopback, using 5,535,065,701 bytes of reported VRAM. The [live records](../results/audit/long/llm/operator/record.json) include the exact tag, digest, generation settings, constrained choices, durations and replies. The longer run had 343 reported input tokens and 44 generated tokens over two requests. Model service time including load and release was 14.59 seconds, or 18.35 seconds including discovery and bridge overhead. The shorter run took 12.61 seconds on the model client. No hosted model API was used. The model ranks existing implementations. Arbitrary source generation and repair lie outside this result.

### Graph decisions

The gate requires at least nine paired rounds, both event and synchronized host clocks, MAD within 12% of median, wins by more than 3% in at least 80% of pairs and separation after accounting for both MADs. [The rule](../src/kernelverdict/timing.py) was unchanged. The production selection comparator is eager. Inductor has a separate verdict.

| Graph | Actual route | Eager µs | Inductor µs | Routed µs | Eager / routed | Host eager / routed µs | Gate vs eager / Inductor |
|---|---|---:|---:|---:|---:|---:|---|
| [Live, 60](../results/audit/paired/llm/graph/graph.json) | eager fallback | 359.06 | 372.51 | 390.77 | 0.92× | 364.30 / 395.22 | No / No |
| [Grid, 60](../results/audit/paired/grid/graph/graph.json) | 4 warps | 367.38 | 317.10 | 305.70 | 1.20× | 376.64 / 314.09 | Yes / No |
| [Grid, 300](../results/audit/long/grid/graph/graph.json) | 2 warps | 370.32 | 316.34 | 303.89 | 1.22× | 371.10 / 305.35 | Yes / No |
| [Live, 300](../results/audit/long/llm/graph/graph.json) | 8 warps | 353.85 | 317.05 | 288.80 | 1.23× | 355.31 / 289.68 | Yes / No |

The routed graphs had relative L2 errors below 2.82e-7 against the decomposed reference. For the 300-call live graph, the routed median plus MAD was about 301.83 µs. Inductor's median minus MAD was 297.65 µs before even applying the 3% margin. The faster routed median cannot support a robust win. In this workload, fixed search is the simpler default.

## What establishes the three fixes

* **Diagnostics.** [Clean and negative controls](../results/audit/sanitizer-controls.json) covered memcheck, initcheck, racecheck and synccheck. Every clean control passed and every defect produced its intended report and exit 42. The [first large strict run](../results/audit/initcheck-budget-rejection.json) stopped at the memory guard. Zero tool errors with an incomplete target correctly resulted in rejection. Splitting large initcheck verification into two fresh targets retained every numerical case and the 1 GiB reserve. Each accepted diagnostic now has scope, image hashes, a tool-specific log, target marker and exit status. The Windows debugger interface was enabled system-wide. The host's performance counter policy remains restricted.
* **Hardware profiling.** CUPTI 13.5 collected launch geometry, device durations and resources after timing. [Nsight Systems](../results/audit/systems.json) independently recorded three kernels for eager and two for the four-warp route. [Nsight Compute](../results/audit/counters.json) recorded a single native Windows replay of that exact four-warp binary with identical input bytes. Both output buffers matched the WSL reference execution byte for byte on the same physical GPU. The profiled launch took 104.032 µs, with 95.56% achieved occupancy, 33,560,320 DRAM read bytes and 1,837,568 DRAM write bytes. These counters apply only to that replay, including its cache state. They cannot be attributed to the two- or eight-warp variants. [Original metric fields](../results/audit/counter-fields.csv) and [instruction analysis](HARDWARE_MODEL.md) support inspection. The failed Torch CUPTI 12.8 path remains documented.
* **Live optimization.** Two separate local inference runs produced constrained choices and confirmed unloading before allocation. The verifier independently checked membership, numerical outputs and sanitizer evidence before timing. Separate processes reused the matching strict decision or visibly fell back to eager. [Recompute the paired decisions](../experiments/paired.py) with the commands below.

## Recheck saved evidence

```bash
python experiments/paired.py results/audit/paired --check-only
python experiments/paired.py results/audit/long --batch 300 --check-only
pytest -q tests/test_audit.py tests/test_native_replay.py
```

These checks validate published records. A fresh GPU execution requires the [runbook](GPU_RUNBOOK.md). Paired measurements use package source digest `13049da9…` from revision `d48399b`. The subsequent cache and layout fixes changed the source digest, so new dispatchers deliberately reject earlier caches. Private launch manifests, binaries, model weights, raw system traces and writable caches remain local.

## Release verification after the dispatch fixes

The [package revision](https://github.com/prathamsingh404/kernel-verdict/commit/83adcfd) used for the release checks has source digest `338a3302f52c16bab43c8e657c530c37ea9675356a4a904e9f59abb6f532a6ab`. These checks are separate from the two matched search experiments above.

| Scope | Observation | Decision |
|---|---|---|
| [Strict qualification](../results/audit/qualification/README.md) | 14/14 jobs, 56 clean tool results and 47 CUPTI kernel activities. Eleven operations, a native add and two trusted submissions. | All 14 candidates verified. No built-in promotion. |
| [Evaluation plan](../results/audit/evaluation/README.md) | 27/27 jobs, 83 verified trials and 13 pruned configurations under the ordinary policy. | Two promotions, RMSNorm at 4096×1024 and residual RMSNorm at 2048×2048. The 83 trials did not run the four diagnostic tools. |
| [Evaluation graph](../results/audit/evaluation/projection/graph.json) | A two-warp operator measured 109.18 µs versus eager at 185.05 µs. The graph measured 272.25 µs routed versus 322.43 µs eager and 286.94 µs Inductor. | Neither graph comparison qualified. |
| [Five-shape routing](EXPERIMENTS.md#fresh-input-comparison-of-routing-and-a-fixed-kernel) | Synchronized wall medians of 396.59 µs routed, 180.40 µs fixed and 134.21 µs eager. New inputs and one held-out shape. | Correct reuse and fallback. Routing was the slowest option on this mix. |

The strict FP16 LayerNorm constant case returned a residual of 5.96e-8 with a zero reference. Read the [absolute error rule](NUMERICAL_CONTRACTS.md#finite-precision-and-layout-examples) before interpreting the recorded relative score. The small strict matrix and broader evaluation overlap and should not be added together as unique workloads.

### Installed wheel on the same GPU

Built version 0.1.0, installed the wheel into a separate target and ran its entry point from outside the repository using the existing GPU dependencies. The local wheel's SHA256 was `5619432d75007b7dedad327d7b4457b2b9a694f2ed56ac44b6225bf9d031e2ca`. The model ranked one candidate under a one-trial budget. This exercises the installation end to end and cannot answer whether the model is a better search strategy.

* The [operator worker](../results/audit/installed/operator/record.json) spent 177.99 s including 16.72 s for model discovery, ranking and release. The model selected four warps and unloaded. The kernel used 39 registers per thread, 16 shared bytes and no spills. All four diagnostics passed, including two separate initcheck targets. Maximum absolute error across ordinary cases was 8.33e-7 or less. CUDA-event medians over 31 rounds of 300 calls were **106.51 µs** for the candidate, **183.06 µs** eager and **131.41 µs** Inductor. The operator cleared both comparisons.
* The [fresh graph worker](../results/audit/installed/graph/graph.json) reused the strict decision on seed 142. Routed, eager and Inductor measured **281.81, 350.57 and 306.68 µs** respectively. The route cleared eager at **1.24×** and missed the Inductor gate. Its relative L2 error was 2.81e-7. CUPTI captured two routed kernels and three eager kernels.
* The first export stopped with `compiled binary changed`. The shared compiler cache returned the source-checkout image. The installed image contained a different source path in debug information. Both `cuobjdump -sass` outputs had SHA256 `719340308692b7ef0e948e8a4f3158abf6b061ed73d2bca7d96878d07643ef00`. A fresh, isolated Triton cache rebuilt the exact installed image, digest `84bb357e…`. [Two Windows launches](../results/audit/installed/replay.json) each matched all output bytes on the same physical GPU. The original Nsight Compute counter values remain specific to the earlier `c6235941…` image. No counter permissions were broadened.

### Recompute release decisions without rerunning CUDA

```bash
python experiments/check_matrix.py benchmarks/qualification.json results/audit/qualification
python experiments/check_matrix.py benchmarks/evaluation.json results/audit/evaluation
pytest -q tests/test_audit.py
```

The matrix checker compares workload, policy, source scope for strict submissions, case coverage, tool target markers, timing summaries, paired order and selection against saved evidence. The tests check the fixed choice, held-out fallback, installed model request, operator decision, graph reuse, replay hashes and figure. These are consistency checks on trusted records. For fresh measurements follow the [GPU runbook](GPU_RUNBOOK.md).

[Local test output](../results/audit/tests.txt) shows 137 passing tests. Separate selection runs passed all 25 GPU tests and all 112 CPU tests. The full run already includes both groups. Lint and formatting passed. The GitHub workflow runs CPU checks only.
