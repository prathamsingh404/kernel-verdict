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
