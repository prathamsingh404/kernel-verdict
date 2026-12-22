# KernelVerdict

**Correctness-Gated, Hardware-Aware GPU Kernel Generation, Autotuning and Optimization Engine**

KernelVerdict answers a practical question. Given a tensor operation and the GPU in front of you, which implementation can you justify using?

The Python package `kernelverdict` generates Triton candidates, compiles selected CUDA C++ kernels, checks each one against an independent mathematical reference and measures the survivors against PyTorch. The `kvbench` command saves evidence for one specific workload. A runtime dispatcher reuses eligible configurations. A graph benchmark tests whether the savings survive the cost of selecting a kernel and running the next operation.

[GPU audit](docs/AUDIT.md) · [Quick start](#quick-start) · [Operations](#supported-operations) · [Hardware runbook](docs/GPU_RUNBOOK.md) · [Evidence guide](#reading-a-run) · [Limitations](docs/LIMITATIONS.md) · [Specification coverage](docs/REQUIREMENTS_TRACEABILITY.md)

## What happened on the RTX 5050 Laptop

**Three of four strict graph comparisons beat eager PyTorch. None established a robust graph win over TorchInductor.** The experiment fused residual addition and RMS normalization on two 2048 × 2048 FP32 matrices, then measured a new input through a 128-column projection. Every graph call included the dispatch cost. The operator and graph use separate workers and different input seeds.

![Four measured projections, including the fallback](results/audit/graph-comparison.svg)

The [longer live search](results/audit/long/llm/operator/record.json) selected eight warps. The operator measured **106.61 µs** against 182.81 µs eager and 138.52 µs Inductor. The [corresponding graph](results/audit/long/llm/graph/graph.json) measured **288.80 µs** against 353.85 µs eager and 317.05 µs Inductor. That is a 1.23× graph speedup against eager. The graph comparison with Inductor did not clear the variability margin.

The fixed search also won against eager at both batch sizes. The shorter live run fell back to eager because verified candidates varied too much. The live model used 12.61–14.59 seconds for ranking. The grid had direct access to the same four-warp candidate. **There is no evidence here that the model improves on grid search.** See the [full comparison](docs/AUDIT.md), [60-call records](results/audit/paired/summary.json) and [300-call records](results/audit/long/summary.json).

### Evidence from this machine

| Check | Observed outcome |
|---|---|
| [Compute Sanitizer](results/audit/sanitizer-controls.json) | Four clean controls passed. Four intentional defects triggered the expected tools. Strict candidates require complete evidence for all four tools. |
| [CUDA activity](results/audit/activity-operator.json) and [Nsight Systems](results/audit/systems.json) | Real device events. Three launches for eager projection and two for the four-warp route. |
| [Nsight Compute](results/audit/counters.json) | One pinned four-warp native replay matched the WSL output twice. Achieved occupancy was 95.56%. The counter run measured 33,560,320 DRAM read bytes and 1,837,568 write bytes. |
| [SM120 probes](results/audit/architecture.json) | FP16 and BF16 matrix products executed. Disassembly showed HMMA. Separate assembly controls tested target-specific instructions. |
| [Constructed defects](results/mutations.json) | A single random comparison caught one of four. The full judge caught all four. |
| [Strict qualification](results/audit/qualification/README.md) | 14/14 jobs verified, 56 clean tool results and 47 device activities. No promotions on these small cases. |
| [Current evaluation](results/audit/evaluation/README.md) | 27/27 jobs completed with 83 verified trials, 13 pruned and two built-in promotions under the ordinary policy. |
| [Installed wheel](results/audit/installed/operator/record.json) and [graph](results/audit/installed/graph/graph.json) | Separate one-candidate live check. Four warps won both operator comparisons. The projection measured 281.81 µs versus 350.57 µs eager and 306.68 µs Inductor. Only the eager comparison qualified. |
| [Mixed RMSNorm inputs](results/audit/route-study.json) | Five calls including a new shape took 396.59 µs routed, 180.40 µs fixed and 134.21 µs eager on the host clock. Eager was fastest. |
| [Test log](results/audit/tests.txt) | 137 tests passed. Reruns with only the 25 GPU tests and only the 112 CPU tests also passed. |
| [Original study](results/study/README.md) | 27 jobs, 83 verified trials, 13 pruned. These historical runs used observable checks and the earlier host clock. |

The [initial graph](results/before/graph.json) took 2,323 µs routed versus 340 µs eager because every lookup touched the mounted filesystem. Caching resolved decisions removed most of that cost. The follow-up also caches missing routes. The [before](results/audit/misses-before.json) and [after](results/audit/misses-after.json) measurements cover repeated missing lookups only. Call `refresh()` when retuning a live dispatcher.

The graphs use synthetic inputs on one laptop. Successful finite tests do not establish safety on every possible input. The Windows GPU debugger interface is enabled on this development machine. Performance counters remain restricted. The [runbook](docs/GPU_RUNBOOK.md) documents the host setting and the individual profiling steps.

## Quick start

Use Linux or a CUDA-capable WSL2 distribution. This revision was exercised on Ubuntu 24.04 under WSL2 with Python 3.12.3, upstream Triton 3.5.1, PyTorch 2.9.1+cu128, CUDA toolkit 12.8.93 and host driver 621.40. The CUDA runtime reported an RTX 5050 Laptop GPU, compute capability 12.0 and 20 SMs. The driver advertised CUDA 13.5 separately. See the [audited Python environment](results/audit/environment.txt) and [device record](results/calibration.json).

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

Each output folder must be new. Omit `--out` to get a timestamped directory. The graph command uses the same cache and a new seed. A route of `eager` means no eligible winning configuration matched. A candidate can pass every correctness check, run more slowly and never be selected. If all trials are rejected or pruned, tuning exits with code 2. An unavailable requested profile or Inductor comparison blocks promotion and yields code 3 when candidates otherwise passed. See `missing_evidence` and the recorded errors.

### Verify the tools on your machine

Use the [GPU runbook](docs/GPU_RUNBOOK.md) for the tested Windows and WSL setup, device permission boundaries and exact replay commands. Start with the small controls before invoking strict mode on a large workload.

```bash
python -m pip install -e '.[profile]'
python scripts/check_sanitizer.py
kvbench tune add --m 9 --n 257 --layout stride --seed 103 --strict --profile \
  --budget 1 --seconds 600 --out runs/strict-probe
```

The controls must detect four deliberately introduced faults and accept the corresponding clean runs. The tuner verifies real kernels with memcheck, initcheck, racecheck and synccheck. Each target confirms the GPU binary hashes and verification scope. Large initcheck runs use separate processes for the ordinary and guarded output paths. A zero-error summary from a process that stopped early is insufficient.

With the optional profile extra, the CLI resolves the CUPTI 13 binding before Torch, then captures device activity after timing. This worked on the audited laptop even though the original Torch profiler failed. Nsight Systems measures a separately labeled projection. The Windows Nsight Compute bridge replays one supported FP32 kernel ABI with pinned inputs and binary, using a local administrator invocation if required. The repository never changes system permissions.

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
| `--method` | grid | Choose grid, random, analytical, halving or live llm ranking |
| `--model`, `--ollama-host` | absent, local | Installed local tag and server location. Use windows for Windows loopback from WSL. |
| `--seed` | 42 for tune, 142 for graph | Input generation and schedule randomization |
| `--batch`, `--repeats` | 30, 11 | Calls per sample and paired timing rounds |
| `--headroom`, `--limit` | 1024, 2048 | Requested free reserve and work estimate in MiB for tuning |
| `--no-prune` | off | Disable heuristic estimates. Hard compatibility checks remain. |
| `--strict` | off | Require sanitizer evidence or only reuse strict decisions |
| `--profile` | off | Require GPU activity after timing, via CUPTI or the Torch profiler fallback |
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

For live search, start an idle local-only Ollama server on loopback port 11434. Set `LOCAL_MODEL` to a tag from `ollama list`. The [runbook](docs/GPU_RUNBOOK.md#use-an-installed-local-model) gives the exact server settings. The following example runs the CLI in WSL with Ollama on Windows. Omit `--ollama-host windows` for Ollama on Linux.

```bash
kvbench tune residual_rms --m 2048 --n 2048 --method llm \
  --model "$LOCAL_MODEL" --ollama-host windows --budget 2 \
  --strict --profile --inductor --seconds 1200 --batch 300 --repeats 31 \
  --cache runs/live-cache --out runs/live
kvbench graph residual_rms --m 2048 --n 2048 --strict --profile --inductor \
  --seconds 900 --batch 300 --repeats 31 --cache runs/live-cache --out runs/live-graph
```

A short-lived process queries the GPU and filters the search space before inference. The model chooses one name at a time from a shrinking list. The client checks the local weight digest and records residency, response tokens, durations and prompts. It requires an empty server before and after inference and fails on invalid responses. The benchmark uses fresh Torch initialization after unloading. All candidates face the same verification and timing criteria as the fixed search. The model never supplies executable code.

For an offline order file, the separate helper can generate a list once from a local server.

```bash
python scripts/propose.py "$LOCAL_MODEL" "FP32 RMSNorm 128 by 1024 on SM120" \
  triton-1024-4-1 triton-1024-2-1 triton-1024-8-1 triton-1024-1-1 \
  --out runs/order.json
kvbench tune rmsnorm --m 128 --n 1024 --order runs/order.json --budget 2
```

The paired experiments use live requests and save their responses. Run `python experiments/paired.py runs/paired --batch 300 --model "$LOCAL_MODEL" --ollama-host windows` to compare two live choices with two fixed choices. Add `--check-only` to check an existing run without loading any model.

## Reading a run

| File or field | What to inspect |
|---|---|
| `record.json` | Workload, policy, package digest, hardware, tools, telemetry, reference errors, trials, timing order, samples and winner |
| `trials.<name>.status` | Pruned, rejected or verified under the specified policy |
| `guarded` and `normal` | Per-input maximum absolute error and relative L2 |
| `diagnostics.status` | A value of `not_requested` means no sanitizer result. Inspect strict failures separately. |
| `diagnostics.checks.<tool>.phases` | Per-process summaries, execution markers, elapsed seconds and return codes |
| `proposal.json` | Local model identity, admissible choices, per-request token and duration records and confirmed unload |
| `comparisons`, `missing_evidence` | Independent decisions against eager and Inductor, plus unavailable requested evidence |
| `timings.<name>.activity` | Per-launch CUPTI timing, grid, block, register and shared-memory details when available |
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
python experiments/check_matrix.py benchmarks/evaluation.json runs/reproduction
python experiments/route_study.py runs/reproduction runs/route-study.json
```

The report writes a Markdown table with a link to every raw record. Compare it with the [current matrix](results/audit/evaluation/README.md). The routing study fits one configuration to four shapes and measures five shapes on fresh inputs, including a held-out case. The [runbook](docs/GPU_RUNBOOK.md) covers the separate strict qualification and wheel test. The CPU workflow runs `pytest -m 'not gpu'`. Passing it alone says nothing about device execution. To check packaging separately, build with `python -m pip wheel --no-deps . -w dist` and install the wheel into an environment containing the required GPU dependencies.

### Findings from the original study

* **Pruning.** The 128 × 33 add study reduced evaluated choices from 18 to 5. Elapsed time was 2.94 seconds with pruning and 2.61 seconds without it. Compilation cache order and laptop variability matter. The data do not establish a wall-time saving.
* **Shape transfer.** A four-warp RMSNorm configuration suggested by 1024 rows was correct at 777 rows. The holdout sweep favored two warps among candidates. Eager retained the actual deployment decision.
* **Selection bias.** On four RMSNorm shapes, choosing the best observed candidate for each shape averaged 34.10 µs wall time versus 35.09 µs for the best fixed candidate. The per-shape numbers reuse tuning data and omit lookup costs. They are an optimistic estimate.
* **Diagnostic integrity.** The first WDDM probe and Torch profiler failed. The [audit](docs/AUDIT.md) shows the subsequent sanitizer controls, CUPTI activities and hardware counters. The [known issues](docs/KNOWN_ISSUES.md) explain what changed.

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

## Running the worker under WSL

Run the worker under Linux or WSL. Native Windows testing exposed two dependencies on Linux, the fcntl worker lock and libcuda.so.1. On WSL the CPU suite passed 112 tests. The offset softmax case with 97 rows, 257 columns and budget 3 verified all three Triton candidates. Check numerical verification before comparing timing samples.
