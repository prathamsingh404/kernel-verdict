# KernelVerdict

**Correctness-Gated, Hardware-Aware GPU Kernel Generation, Autotuning and Optimization Engine**

KernelVerdict answers a practical question. Given a tensor operation and the GPU in front of you, which implementation can you justify using?

The Python package `kernelverdict` generates Triton candidates, compiles selected CUDA C++ kernels, checks each one against an independent mathematical reference and measures the survivors against PyTorch. The `kvbench` command saves evidence for one specific workload. A runtime dispatcher reuses eligible configurations. A graph benchmark tests whether the savings survive the cost of selecting a kernel and running the next operation.

[Quick start](#quick-start) · [Operations](#supported-operations) · [Measurements](#what-happened-on-the-rtx-5050-laptop) · [Full study](results/study/README.md) · [Evidence guide](#reading-a-run) · [Limitations](docs/LIMITATIONS.md) · [Specification coverage](docs/REQUIREMENTS_TRACEABILITY.md)

## What happened on the RTX 5050 Laptop

The most useful result came from a kernel that won its microbenchmark. It fused a residual addition with RMS normalization on two 2048 × 2048 FP32 matrices. The generated program used one Triton program per row and four warps. It reported 39 registers, 16 bytes of shared memory and zero spills.

| Median interval in µs | PyTorch eager | Inductor | KernelVerdict |
|---|---:|---:|---:|
| [Operator, CUDA events](results/study/projection/record.json) | 207.59 | 150.31 | **127.63** |
| Operator, host wall | 189.20 | 138.91 | **118.50** |
| [Normalization plus projection, CUDA events](results/study/projection/graph.json) | 338.10 | **290.83** | 298.57 |
| Normalization plus projection, host wall | 315.37 | **274.52** | 278.86 |

The operator measured **1.63× versus eager** on the event clock. Its maximum absolute difference from the FP64 reference was 8.32e-7 across seven input cases. The graph used fresh data and multiplied the normalized result by a 2048 × 128 weight. Its routed median was lower than eager's, but the variability was too high to pass the graph gate. Inductor had the lowest graph median. **This run does not establish an end-to-end speedup.**

There was a worse result during development. A file metadata check on every dispatch made the [first routed graph](results/before/graph.json) take 2,323 µs against 340 µs for eager. On this WSL mount, a thousand metadata calls took about two seconds. Caching resolved decisions in memory removed that cost. The [first rerun](results/after/graph.json) measured 335 µs routed and 375 µs eager. Both records are retained so the regression is reproducible.

### How much passed

| Evidence from the local run | Outcome |
|---|---|
| [Test suite](results/pytest.txt) | 67 passed, including actual CUDA launches |
| [Planned jobs](results/study/README.md) | 27 of 27 had at least one candidate pass the requested checks |
| Candidate trials | 83 tested, 83 passed numerical and observable checks, 13 additional configurations pruned. Trials include repeats across jobs. |
| Performance decisions | One job promoted a built-in candidate. All others kept eager. |
| [Constructed defects](results/mutations.json) | A single random comparison caught one of four. The full judge caught all four. |
| [Strict diagnostics](results/strict.json) | Rejected the candidate when Compute Sanitizer could not initialize WDDM debugging |
| [GPU activity trace](results/profile.json) | CUPTI reported an invalid device. No CUDA activity rows were available. |

These are synthetic workloads on one laptop. Compiler resource counts and CUDA-event intervals are available. Successful sanitizer validation, achieved occupancy, physical memory traffic, broad production coverage and generalized speedups remain unestablished.

## Quick start

Use Linux or a CUDA-capable WSL2 distribution. This revision was exercised on Ubuntu 24.04 under WSL2 with Python 3.12.3, upstream Triton 3.5.1, PyTorch 2.9.1+cu128, CUDA toolkit 12.8.93 and host driver 621.40. The CUDA runtime reported an RTX 5050 Laptop GPU, compute capability 12.0 and 20 SMs. The driver advertised CUDA 13.5 separately. See the [Python environment](results/environment.txt) and [device record](results/calibration.json).

You need a working NVIDIA driver, a matching CUDA-enabled Torch installation, GCC, Python development headers and a Linux environment for the worker lock. CUDA C++ submissions also need nvcc and matching headers. The default Triton path does not need an LLM, service credentials or a hosted compiler. See [NVIDIA's WSL guide](https://docs.nvidia.com/cuda/wsl-user-guide/) before configuring WSL. Keep the driver on the Windows host. Put latency-sensitive work on the Linux filesystem where possible.

```bash
git clone https://github.com/prathamsingh404/kernel-verdict.git
cd kernel-verdict
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install triton==3.5.1
python -m pip install -e '.[dev]'

nvidia-smi
kvbench doctor
python scripts/smoke.py
```

Use a CUDA wheel compatible with your driver and GPU. The smoke program adds 257 elements with a masked final tile, synchronizes and requires exact agreement. If the compiler cannot find Python.h, install the development package for your interpreter. The checked-in `scripts/activate-wsl.sh` only applies to an existing isolated installation at `/opt/kernelverdict`. Ordinary virtual environments can use their own activation script.

For the independent CUDA runtime probe, run these commands with the toolkit on PATH.

```bash
nvcc -arch=native -Xptxas=-v scripts/probe.cu -o /tmp/kvprobe
/tmp/kvprobe
compute-sanitizer --error-exitcode 42 /tmp/kvprobe
```

The probe should print the detected device and 42. The last command checks a different property. A correct value can coexist with a failed diagnostic.

### Run a first search

```bash
kvbench tune softmax --m 97 --n 257 --layout offset --budget 3
kvbench tune matmul --m 129 --n 193 --k 65 --dtype fp16 --method random --seed 7
kvbench tune residual_rms --m 2048 --n 2048 --budget 3 --batch 60 --inductor --out runs/demo
kvbench graph residual_rms --m 2048 --n 2048 --batch 30 --inductor --out runs/demo-graph
```

Each output folder must be new. Omit `--out` to get a timestamped directory. The graph command uses the same cache and a new seed. A route of `eager` means no eligible winning configuration matched. A candidate can pass every correctness check, run more slowly and never be selected. If all trials are rejected or pruned the tuning command exits with code 2. Inspect the saved record for the reason.

## Supported operations

Inputs are rank-two matrices of a single dtype. Unless indicated otherwise, operands have the same shape, operations run along the last dimension and the dense output has the same shape and dtype as the first input. The order of arguments is part of the contract.

| CLI key | Inputs | Definition |
|---|---|---|
| `add` | x, y | Elementwise sum. Triton and FP32 CUDA C++. |
| `silu` | x | x times sigmoid of x |
| `fma` | x, y, z | x times y plus z |
| `rmsnorm` | x | Divide by the row root mean square with epsilon |
| `layernorm` | x | Center and normalize with population variance and no affine parameters |
| `softmax` | x | Stable row softmax with maximum subtraction |
| `swiglu` | x, y | SiLU of x multiplied by y |
| `rope` | x, cosine, sine | Split-half rotary transform with even N and full-size cosine and sine |
| `sum` | x | Row sum with M × 1 output |
| `matmul` | x, y | M × K by K × N with tiled FP32 accumulation |
| `residual_rms` | x, y | Normalize the FP32 residual sum with RMSNorm |

M ranges from 1 to 65,535. N and nonzero K range from 1 to 8,192. A memory check can reject a shape before allocation. The bounds describe legal inputs, not a claim that the full space was tested. The storage types are `fp32`, `fp16` and native `bf16` when reported available. The layouts are `dense`, `offset` by one element, inner `stride` of two and `transpose` backing. Numerical definitions, precision rules, domain limits and tolerances are in [Numerical contracts](docs/NUMERICAL_CONTRACTS.md).

## How a candidate earns a decision

1. **Declare the workload.** A frozen contract validates the operation, dimensions, dtype and layout. Hardware discovery reads runtime properties and tool versions. The default memory policy reserves 1 GiB and limits estimated working storage to 2 GiB.
2. **Generate a bounded search.** Pointwise templates vary the column tile and warp count. Row reductions cover a power-of-two padded row with masked loads. Matrix multiplication varies square tiles, warps and pipeline depth with K tiles of 32. The compiler decides vectorization. CUDA C++ add uses the active CUDA stream.
3. **Check the reference and compile.** PyTorch eager is itself checked. With `--inductor`, the same operation goes through full-graph `torch.compile`. A compiler failure remains in the evidence. First launch time is stored separately from warmed execution.
4. **Challenge the numerical contract.** Compare the instrumented and ordinary paths separately to decomposed FP64 formulas. Each runs twice for two normal seeds, zeros, small values, clipped extremes, constants and alternating signs. Check shape, dtype, device, layout, nonfinite values, relative norm, maximum absolute deviation, output aliasing, input storage mutation, repeatability and a softmax invariant. Poisoned outputs detect incomplete stores.
5. **Check observable boundaries.** Two 64-element guards surround the output during instrumented execution. In strict mode, memcheck, initcheck, racecheck and synccheck must each return clean tool evidence. The first failure stops that candidate. Guards alone cannot establish race freedom or detect arbitrary reads.
6. **Benchmark survivors.** Prepare inputs once. Allocate output on every call on both sides. Exclude compilation, warmup, input generation, verification and profiler overhead. Pair shuffled rounds with their reverse ordering. Record synchronized CUDA events and wall time for each batch.
7. **Promote conservatively.** Require at least nine paired rounds. On both clocks the median absolute deviation must be at most 12% of each median. At least 80% of pairs must win by over 3%. Candidate median plus MAD must also be below 97% of eager median minus MAD. Among qualifying candidates the lowest wall median wins. This heuristic does not confer statistical significance.
8. **Recheck in context.** A new workload, layout, source digest, software stack or diagnostic policy requires a matching decision. Graph validation checks fresh data and times the routed module including lookup and the following projection. Operator and graph verdicts are independent.

See the [architecture](docs/ARCHITECTURE.md), [hardware model](docs/HARDWARE_MODEL.md) and [benchmark protocol](docs/BENCHMARK_METHODOLOGY.md) for more detail.

## Experiment controls

| Option | Default | Behavior |
|---|---|---|
| `--m`, `--n`, `--k` | 128, 1024, 0 | K is required for matmul and must be zero otherwise |
| `--dtype`, `--layout` | fp32, dense | Select exact precision and storage recipe |
| `--budget` | 4 | Count attempted configurations, including failed builds, up to 32 |
| `--seconds` | 300 | Bound the CLI child including startup. Up to 3,600 seconds. |
| `--method` | grid | Choose grid, random, analytical or halving |
| `--seed` | 42 for tune, 142 for graph | Input generation and schedule randomization |
| `--batch`, `--repeats` | 30, 11 | Calls per sample and paired timing rounds |
| `--headroom`, `--limit` | 1024, 2048 | Requested free reserve and work estimate in MiB for tuning |
| `--no-prune` | off | Disable heuristic estimates. Hard compatibility checks remain. |
| `--strict` | off | Require sanitizer evidence or only reuse strict decisions |
| `--profile` | off | Capture separate Torch profiler traces after timing |
| `--inductor` | off | Measure a compiled PyTorch comparison |
| `--cache` | runs/cache | Trusted local decision registry |
| `--order` | absent | Prefer known candidate names from a JSON list |
| `--trusted-source` | absent | Run a reviewed local Python or CUDA submission |

Use `kvbench tune --help` and `kvbench graph --help` for command-specific options. The graph command accepts add, swiglu and residual_rms. Direct Python use should also keep one active tuning experiment per GPU.

### Reuse a decision from Python

```python
from pathlib import Path
import torch
from kernelverdict.dispatch import Dispatcher

route = Dispatcher(Path("runs/cache"))
with torch.no_grad():
    x = torch.randn((2048, 2048), device="cuda", dtype=torch.float32)
    y = torch.randn_like(x)
    output = route("residual_rms", x, y)
    print(route.last, output.shape)
```

The router inspects inputs on every call. A missing, malformed or mismatched record falls back to the contract's eager implementation. Use the default stream on cuda:0 for accelerated dispatch. Gradient-bearing tensors and autocast bypass selection. The warm path caches resolved records. Call `route.refresh()` after replacing cache files, and restart after changing the package or runtime. A checksum protects against accidental damage. Only use a trusted, private cache. A launch failure that could have damaged the CUDA context should end that process.

## Evaluate your own implementation

**Only run code you have reviewed.** The worker runs with your account's access. A timeout is not a sandbox. Read the [security model](docs/SECURITY.md).

```bash
kvbench tune add --m 128 --n 1024 --budget 2 --trusted-source examples/submitted_add.py
kvbench tune add --m 128 --n 1024 --budget 2 --trusted-source src/kernelverdict/add.cu
kvbench tune add --m 9 --n 257 --budget 1 --strict
kvbench tune rmsnorm --m 128 --n 1024 --order examples/order.json --profile
```

* The [Triton example](examples/submitted_add.py) implements `launch(out, xs, config)`. It writes to the supplied output and returns the compiled kernel for metadata. It explicitly rejects unsupported inputs. Your launcher must use the current stream and honor the declared tensor strides.
* The [CUDA example](src/kernelverdict/add.cu) exposes the C-linkage `launch` ABI for FP32 addition. It accepts output, two inputs, dimensions, input strides, threads and stream. The harness compiles the file in a private temporary directory and reads the CUDA launch status.
* Submitted code is evaluated with the same reference and timing machinery. Its source is copied to the run folder. It cannot register as a built-in implementation. A submission that raises an error or fails the judge is recorded. Remaining admissible configurations may still run.
* For a regression check, repeat the same workload, policy and seeds on both revisions. Compare per-case errors first, then raw paired intervals and the eager baseline. A changed baseline can invalidate an apparent gain.

### Optional local proposals

Search works without model access. The [example order](examples/order.json) is a fixed list for replay. It contains no model measurements. A proposal can prioritize an existing grid entry and cannot change the oracle, acceptance rules or source code. Invalid or duplicate names are rejected.

For a local Ollama instance you already operate, use a local model and keep cloud services disabled. The helper targets loopback on port 11434. It records the prompt and response and requests model unloading. Verify the GPU is free again before benchmarking.

```bash
python scripts/propose.py "$LOCAL_MODEL" "FP32 RMSNorm 128 by 1024 on SM120" \
  triton-1024-4-1 triton-1024-2-1 triton-1024-8-1 triton-1024-1-1 \
  --out runs/order.json
kvbench tune rmsnorm --m 128 --n 1024 --order runs/order.json --budget 2
```

The replay path was tested. The live server was unavailable in this evaluation. No comparisons against a live LLM are claimed.

## Reading a run

| File or field | What to inspect |
|---|---|
| `record.json` | Workload, policy, package digest, hardware, tools, telemetry, reference errors, trials, timing order, samples and winner |
| `trials.<name>.status` | Pruned, rejected or verified under the specified policy |
| `guarded` and `normal` | Per-input maximum absolute error and relative L2 |
| `diagnostics.status` | A value of `not_requested` means no sanitizer result. Inspect strict failures separately. |
| `resources` | Compiler registers, spills, shared memory, estimated occupancy ceiling or nvcc compiler log |
| `timings` | Median, MAD, minimum, maximum, individual event and wall samples, logical GB/s |
| `<configuration>/code.ptx`, `code.cubin` | Local emitted compiler artifacts for Triton candidates |
| `graph.json` | Actual route, independent graph errors, raw timings and graph verdict |
| `runs/cache` | Built-in configuration decisions keyed by exact scope and environment |

Treat generated PTX, binary artifacts and traces as local build output. Public results include portable JSON, generator code, configurations and source examples. Avoid distributing private paths or cached executable files. If a process ends before writing a winner, its partial record is incomplete.

## Reproduce the study

Run from the repository root in the configured environment. Review the two bundled submissions and the [plan](benchmarks/evaluation.json) before enabling them. The study includes CUDA compilation and Inductor. Set a new output directory for each repetition.

```bash
ruff check
ruff format --check
pytest -q -ra
pytest -q -m gpu
python scripts/calibrate.py
python experiments/mutations.py
export TORCHINDUCTOR_COMPILE_THREADS=1
python experiments/run.py benchmarks/evaluation.json runs/reproduction --trusted-sources
python experiments/report.py benchmarks/evaluation.json runs/reproduction
```

The report writes a Markdown table with a link to every raw record. Compare it with the [published matrix](results/study/README.md). The CPU workflow runs `pytest -m 'not gpu'`. Passing it alone says nothing about device execution. To check packaging separately, build with `python -m pip wheel --no-deps . -w dist` and install the wheel into an environment containing the required GPU dependencies.

### What to examine beyond speed

* **Pruning.** The 128 × 33 add study reduced evaluated choices from 18 to 5. Elapsed time was 2.94 seconds with pruning and 2.61 seconds without it. Compilation cache order and laptop variability matter. The data do not establish a wall-time saving.
* **Shape transfer.** A four-warp RMSNorm configuration suggested by 1024 rows was correct at 777 rows. The holdout sweep favored two warps among candidates. Eager retained the actual deployment decision.
* **Selection bias.** On four RMSNorm shapes, choosing the best observed candidate for each shape averaged 34.10 µs wall time versus 35.09 µs for the best fixed candidate. The per-shape numbers reuse tuning data and omit lookup costs. They are an optimistic estimate.
* **Diagnostic integrity.** On this machine both Compute Sanitizer 12.8 and 13.5 failed to initialize the WDDM debugger interface. GPU activities were missing from Torch profiler. Read [known issues](docs/KNOWN_ISSUES.md) before interpreting an empty trace or a strict rejection.

## Project guide

| Area | Starting point |
|---|---|
| Specification and review | [Original brief](docs/MASTER_SPEC.md), [traceability](docs/REQUIREMENTS_TRACEABILITY.md), [roadmap](docs/ROADMAP.md), [development log](docs/DEVELOPMENT_LOG.md) |
| Design | [Architecture](docs/ARCHITECTURE.md), [decisions](docs/DECISIONS.md), [hardware](docs/HARDWARE_MODEL.md) |
| Mathematics and measurement | [Contracts](docs/NUMERICAL_CONTRACTS.md), [benchmark methodology](docs/BENCHMARK_METHODOLOGY.md), [experiment analysis](docs/EXPERIMENTS.md) |
| Background | [Related work and comparison](docs/RELATED_WORK.md), [investigation log](docs/RESEARCH_LOG.md) |
| Implementation | [Python package](src/kernelverdict), [GPU templates](src/kernelverdict/kernels.py), [search](src/kernelverdict/tuning.py), [runtime](src/kernelverdict/dispatch.py) |
| Extending the project | [Tests](tests), [contributing](CONTRIBUTING.md), [security](SECURITY.md), [limitations](docs/LIMITATIONS.md) |

KernelVerdict focuses on bounded, deterministic forward operations. It has no inference server, general training compiler, formal safety proof or universal architecture claim. The [external adapters](src/kernelverdict/adapters.py) translate selected dimensions only. The local runs do not qualify as official benchmark submissions.

The project is distributed under the [MIT license](LICENSE). For research use, cite the [software metadata](CITATION.cff), Git revision, device, compiler stack and exact experiment plan.
