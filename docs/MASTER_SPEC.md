Project 3 — Automated GPU Kernel Optimization and Verification Engine
Original project name: KernelFoundry

Domains: CUDA, GPU architecture, AI compilers, Triton, high-performance computing, automated optimization and LLM inference infrastructure.

Target companies: NVIDIA, AMD, Intel, Qualcomm, PyTorch, Modular, Luminal, FlashInfer, DeepSeek, Google, OpenAI and emerging AI infrastructure startups.

I've revisited our original research from December 12, along with your previous work on TokenForge, Quanta-Decode and GreenSpace. This third project should develop a much deeper specialization in GPU programming and compiler engineering, rather than becoming another LLM inference runtime.
1. Important new research — including a naming conflict
While updating our original research, I discovered that KernelFoundry is already the name of an ICML 2026 research paper, KernelFoundry: Hardware-Aware Evolutionary GPU Kernel Optimization.

The paper also addresses hardware-aware kernel optimization using language models. We should therefore change the repository name and sharpen our technical direction. 
proceedings.mlr.press


My proposed replacement name is KernelVerdict, emphasizing independently verified kernel correctness and performance.
- Repository: kernel-verdict
- Python package: kernelverdict
- CLI: kvbench
- Full title: KernelVerdict — Correctness-Gated, Hardware-Aware GPU Kernel Generation, Autotuning and Optimization Engine
The project concept remains the third project from our original ranked list.
2. Latest research that changes our approach
Research / project	Relevant contribution
KernelBench	Evaluation of generated GPU kernels
KernelBench-Verified	Stronger correctness, memory efficiency and evaluation methodology
Luminal	Search-based tensor compiler optimization
TileLang	GPU kernel DSL, scheduling and autotuning
KernelFoundry — ICML 2026	Hardware-aware evolutionary kernel optimization
KernelAgent — PyTorch, March 2026	Profiler-guided, multi-agent Triton optimization
Atrex-Bench — July 2026	Evaluation using production-derived operator workloads
KernelOPT — 2026	Dispatch-aware optimization of compiler-generated kernels
Auto-KForge — December 2026	Capability, correctness and coverage in agentic kernel generation
FlashInfer MLSys 2026 competition	AI-generated kernels for inference workloads


GitHub+9
A particularly important December 2026 preprint, Beyond Speedups: Capability, Correctness, and Coverage in Agentic Kernel Generation, argues that headline kernel speedups are insufficient to establish practical usefulness. Another recent study investigates whether generated kernels actually cover real workloads and whether their correctness tests can accept incorrect implementations. 
arxiv.org+1


This means that simply asking an LLM to write Triton code, benchmarking it against PyTorch and selecting the fastest candidate is not a sufficient research contribution anymore.

Our project needs a stronger engineering objective:

Develop a correctness-first kernel optimization platform that automatically discovers which implementations are genuinely faster, under which hardware, tensor shapes, data types and memory layouts, while rejecting unsafe kernels and misleading performance results.
3. How this project differs from your existing work
I don't want this project to become a renamed version of Quanta-Decode or TokenForge.
Project	Primary engineering problem
TokenForge	LLM inference scheduling, batching and KV-cache management
Quanta-Decode	Low-bit GPU kernels and speculative decoding
GreenSpace	GPU spatial partitioning and prefill/decode interference
KernelVerdict	Automated GPU kernel discovery, correctness testing, autotuning, hardware profiling and runtime dispatch

Your previous Quanta-Decode experiments are particularly useful here. You recorded a 3.17× projection-kernel microbenchmark improvement, but that did not translate into a corresponding end-to-end inference speedup.

KernelVerdict should explicitly investigate this distinction.

Instead of developing one optimized implementation of an operation, you will build an engine capable of:
1. Understanding the mathematical contract of an operation.
2. Generating multiple implementation candidates.
3. Rejecting incorrect or memory-unsafe kernels.
4. Exploring hardware-specific optimization configurations.
5. Measuring real performance across diverse input shapes.
6. Selecting an appropriate kernel for each workload.
7. Reusing previously verified configurations.
8. Measuring whether kernel-level improvements survive integration into a larger computation.
4. What the completed system should look like
PyTorch operation or computational graph
RMSNorm · Softmax · RoPE · SwiGLU · LayerNorm · Matmul

Operation contract and workload analysis
Mathematical semantics, tensor shapes, data types, strides and tolerances

Hardware profiler
SM architecture, memory, bandwidth and resources

Kernel generator
Triton templates, CUDA and optional LLM proposals



Autotuning and candidate search
Tile sizes · Warps · Pipeline stages · Vectorization · Fusion

Independent acceptance gates
01 — Compilation and execution


02 — Numerical correctness


03 — Shape, layout and mutation testing


04 — Memory and synchronization diagnostics


05 — Reproducible performance measurement



Rejected candidate
Diagnostics and optimization feedback
↻ Repair or search again

Accepted candidate
Validated workload scope and measured latency
↓ Register verified kernel


Shape-aware dispatch and kernel cache
Choose the fastest eligible implementation for the current workload; safely fall back when necessary

Reproducible research artifacts
Kernel source, profiling data, correctness reports, tuning traces, performance maps and integration benchmarks

5. Your laptop is particularly relevant to this research
Your RTX 5050 Laptop GPU is a consumer Blackwell GPU with 8 GB of VRAM. NVIDIA lists the RTX 50-series laptop architecture at CUDA compute capability 12.0. Codex must nevertheless detect the actual device and software capabilities at runtime. 
NVIDIA+1


A significant portion of published GPU-kernel research evaluates expensive data-center GPUs. We can deliberately investigate the consumer-GPU environment instead.
Conceptual hierarchy, not a physical chip floorplan. Registers and shared memory are distinct on-SM resources; the illustration groups them for simplicity.
The central research questions are how memory traffic, launch overhead, register pressure, tile configuration, occupancy and computation intensity affect performance on this particular hardware.

Do not copy SM100/B200 optimizations and assume they will work on SM120. Blackwell is an architecture family, not a guarantee that every chip exposes identical programming capabilities.

TileLang explicitly supports SM120 code paths, while recent FlashInfer competition workloads include data-center Blackwell-specific requirements. This is exactly why hardware detection and capability-aware candidate generation belong in the core architecture. 
GitHub+1


6. Master prompt for Codex
This is the complete engineering specification. Like the previous two projects, Codex must maintain it as a persistent project document, work in small milestones, repeatedly inspect what it has implemented, conduct additional research whenever required, and demonstrate real results before claiming completion.
KernelVerdict
Master Research Engineering Specification, GPU Optimization Architecture and Implementation Roadmap

0. Your role and responsibilities
Act as a senior GPU systems research engineer with multidisciplinary expertise in:
- NVIDIA GPU microarchitecture.
- CUDA C++ programming.
- Parallel computing.
- High-performance computing.
- Triton kernel development.
- GPU memory hierarchies.
- Tensor Core programming.
- Numerical analysis.
- Floating-point arithmetic.
- Deep learning systems.
- AI compiler engineering.
- PyTorch internals.
- TorchInductor.
- Tensor computation graphs.
- Kernel fusion.
- Hardware-aware optimization.
- Constraint-based search.
- Bayesian optimization.
- Performance modeling.
- GPU profiling.
- Memory and synchronization debugging.
- Large language model-assisted code generation.
- Scientific benchmarking.
- Reproducible research engineering.
You are responsible for researching, designing, implementing, testing, benchmarking and documenting a serious open-source project called KernelVerdict.

Do not treat this project as:
- A college assignment.
- A CUDA tutorial repository.
- A collection of unrelated Triton kernels.
- An LLM wrapper.
- A simple benchmark dashboard.
- A reproduction of KernelBench.
- A general-purpose LLM inference server.
- A superficial autonomous coding agent.
- A collection of impressive-looking speedup graphs.
The project should demonstrate engineering capabilities relevant to GPU compiler, AI infrastructure and performance engineering teams at NVIDIA, AMD, Intel, Qualcomm, PyTorch, Google, Modular, FlashInfer, Luminal, DeepSeek and other research-oriented organizations.

Build an independently useful research engineering system grounded in established research.

Do not claim algorithmic novelty without comprehensive prior-work analysis and actual experimental evidence.

The central engineering philosophy is:

A kernel is not an improvement merely because it is faster. It must first be correct for its declared workload, respect its memory and execution contract, and demonstrate measurable performance under reproducible conditions.

1. Project identity
Project name: KernelVerdict

Repository name: kernel-verdict

Python package: kernelverdict

Command-line interface: kvbench

Full project title:

KernelVerdict: Correctness-Gated, Hardware-Aware GPU Kernel Generation, Autotuning and Optimization Engine

Suggested GitHub description:
An open-source GPU kernel engineering platform for correctness-first kernel generation, hardware-aware autotuning, CUDA diagnostics, profiling, shape-dependent dispatch and reproducible performance evaluation.

The previous working name was KernelFoundry.

Do not use KernelFoundry as the final project identity because an ICML 2026 paper already uses that name for hardware-aware evolutionary GPU kernel optimization.

Verify the proposed replacement name against relevant existing projects before release. If another naming conflict is discovered, document it and select a distinctive alternative.

2. Mandatory autonomous development protocol
These instructions apply throughout development, not merely at the beginning.
2.1 Incremental development
Do not generate the entire codebase at once.

Divide the project into small, independently testable engineering milestones.

Every milestone must contain:
1. Research.
2. Technical problem formulation.
3. Implementation planning.
4. Minimal implementation.
5. Unit testing.
6. Real GPU execution where applicable.
7. Correctness analysis.
8. Performance analysis.
9. Source-code review.
10. Documentation.
11. Decision about whether to proceed.
Start with the smallest genuine GPU computation.

Do not generate hundreds of source files before confirming that the development environment can compile and execute a real kernel.
2.2 Mandatory engineering reflection checkpoints
After every three to five meaningful implementation tasks, or whenever a major subsystem is completed, stop adding features and perform a structured review.

A break means switching from implementation to critical analysis, testing and research. Do not insert artificial waiting or sleep commands.

During each checkpoint:
- Re-read this master specification.
- Read AGENTS.md.
- Read the current development roadmap.
- Inspect actual Git diffs.
- Review recently modified source files.
- Run relevant unit tests.
- Run relevant GPU integration tests.
- Inspect actual compiler diagnostics.
- Examine numerical error measurements.
- Inspect raw benchmark timings.
- Confirm synchronization is correct.
- Confirm reference and candidate workloads are equivalent.
- Check whether input preparation is included consistently.
- Check whether allocation policies differ unfairly.
- Check for memory access and synchronization hazards.
- Identify hardware-specific assumptions.
- Identify unnecessary architectural complexity.
- Search current documentation when technical uncertainty remains.
- Fix discovered issues before proceeding.
Never build additional subsystems on top of incorrect measurement infrastructure.
2.3 Continuous research protocol
Whenever encountering:
- An unfamiliar CUDA feature.
- A Triton compilation failure.
- An unsupported Tensor Core instruction.
- Unexpected register usage.
- Low GPU occupancy.
- Incorrect numerical output.
- A suspicious speedup.
- An unexpectedly slow kernel.
- A profiler metric that cannot be interpreted.
- Hardware compatibility problems.
- An unfamiliar memory access pattern.
- A new relevant research paper.
Perform the following:
1. Consult official documentation.
2. Inspect relevant upstream source code.
3. Review associated research papers.
4. Investigate known issues where relevant.
5. Build a minimal controlled experiment.
6. Record actual observations.
7. Revise the implementation if necessary.
Do not invent APIs, compiler flags, profiler counters or hardware capabilities.

Do not assume all Blackwell GPUs support identical instructions.

Do not assume a paper's optimization transfers to another GPU without testing.

If internet access is unavailable, use available local documentation and record that limitation.
2.4 Persistent project memory
Create and maintain:
- AGENTS.md
- docs/MASTER_SPEC.md
- docs/ROADMAP.md
- docs/ARCHITECTURE.md
- docs/RESEARCH_LOG.md
- docs/RELATED_WORK.md
- docs/DEVELOPMENT_LOG.md
- docs/DECISIONS.md
- docs/HARDWARE_MODEL.md
- docs/NUMERICAL_CONTRACTS.md
- docs/BENCHMARK_METHODOLOGY.md
- docs/SECURITY.md
- docs/EXPERIMENTS.md
- docs/KNOWN_ISSUES.md
- docs/LIMITATIONS.md
- docs/REQUIREMENTS_TRACEABILITY.md
Store this complete specification in docs/MASTER_SPEC.md.

Keep AGENTS.md concise. It should explain the project invariants and direct future Codex sessions to the appropriate documentation.

DEVELOPMENT_LOG.md must record:
- Completed tasks.
- Files modified.
- Commands executed.
- GPU environment.
- Tests executed.
- Real results.
- Failed experiments.
- Compiler issues.
- Numerical errors.
- Performance regressions.
- Technical decisions.
- Unresolved problems.
- Exact next implementation step.
Before beginning every subsequent development session, inspect these files and the actual repository.

Do not assume previously reported work was completed without verifying it.
2.5 Definition of done
A GPU-related feature is complete only when:
- The implementation exists.
- Its mathematical behavior is documented.
- Its hardware requirements are documented.
- Its supported tensor shapes and data types are documented.
- Its relevant tests execute.
- Actual GPU execution has been demonstrated where necessary.
- Failure modes are handled.
- Numerical errors are reported.
- Performance claims have real evidence.
- Limitations are documented.
- The feature has passed an engineering checkpoint.
Mocked GPU execution is insufficient evidence.

CPU-only tests must not be described as GPU validation.
2.6 Handling blockers
If CUDA, Triton, a compiler, profiler or external framework cannot be installed:
- Identify the exact blocker.
- Preserve error messages.
- Consult supported installation instructions.
- Attempt reasonable alternatives.
- Continue independent CPU-side development where possible.
- Mark GPU-dependent tasks as blocked.
Never fabricate measurements to compensate for unavailable hardware.

Never download or install unnecessarily large dependencies simply to make the environment look complete.

3. Engineering problem
GPU kernels execute the elementary computations underlying modern AI systems.

Examples include:
- Matrix multiplication.
- Softmax.
- Layer normalization.
- RMS normalization.
- Rotary positional embeddings.
- Activation functions.
- Quantization.
- Dequantization.
- Attention.
- Mixture-of-experts routing.
- Fused tensor transformations.
A mathematically simple operation may have many possible GPU implementations.

Performance depends on:
- Tensor dimensions.
- Data type.
- Memory layout.
- Memory alignment.
- Thread organization.
- Tile configuration.
- Warp count.
- Register usage.
- Shared memory usage.
- Global memory traffic.
- Cache behavior.
- Kernel launch overhead.
- Tensor Core availability.
- Instruction scheduling.
- Synchronization.
- GPU architecture.
- Power limits.
- Temperature.
- Compiler decisions.
A kernel performing well on one tensor shape may perform poorly on another.

A kernel performing well on an NVIDIA B200 may be unsuitable for an RTX 5050.

An LLM-generated kernel may appear correct on ordinary random inputs while failing:
- Non-power-of-two tensor dimensions.
- Noncontiguous layouts.
- Extreme numerical values.
- Small workloads.
- Large workloads.
- Misaligned pointers.
- Different data types.
- Certain reduction patterns.
- Repeated execution.
- Concurrent stream execution.
- Memory boundary conditions.
Furthermore, a kernel can produce correct visible outputs while writing outside its intended memory region or relying on undefined execution behavior.

KernelVerdict must address correctness, coverage, diagnostics, performance and deployability as separate engineering dimensions.

4. Project objectives
4.1 Primary objective
Build a local-first GPU kernel optimization engine that:
1. Accepts a supported PyTorch operation.
2. Loads its independent mathematical contract.
3. Identifies required tensor shapes, layouts and data types.
4. Discovers available GPU capabilities.
5. Generates valid implementation candidates.
6. Compiles candidates for the selected hardware.
7. Executes numerical correctness tests.
8. Executes boundary and adversarial input tests.
9. Detects observable memory-safety violations.
10. Runs supported CUDA diagnostic tools.
11. Benchmarks candidates under controlled conditions.
12. Explores optimization configurations.
13. Collects hardware profiling evidence.
14. Ranks independently accepted candidates.
15. Selects appropriate kernels for different workloads.
16. Caches verified configurations.
17. Integrates selected kernels into small PyTorch computation graphs.
18. Exports reproducible engineering evidence.
4.2 Secondary objective
Allow developers to submit existing CUDA or Triton kernels for evaluation.

This mode should support:
- Compilation.
- Correctness testing.
- Memory diagnostics.
- Performance benchmarking.
- Profiling.
- Configuration tuning.
- Regression testing.
- Workload coverage analysis.
The evaluation framework must remain useful without an LLM.
4.3 Research objective
Investigate:
- Whether deterministic autotuning can match or outperform LLM-guided search under equal budgets.
- Whether stronger correctness tests detect defects missed by conventional random testing.
- How often the fastest kernel configuration changes across tensor shapes.
- Whether hardware-aware pruning reduces tuning cost.
- Whether previously discovered configurations transfer to unseen workloads.
- Whether a shape-dependent dispatcher outperforms a single universally selected configuration.
- Whether kernel-level improvements translate into measurable computation-graph improvements.
- Whether generated kernels demonstrate practical workload coverage on consumer GPUs.
These are research questions, not predetermined conclusions.

5. Relationship to previous projects
This project must remain technically distinct from:
TokenForge
Primarily investigates LLM inference scheduling, batching, KV-cache strategies and runtime behavior.
Quanta-Decode
Primarily investigates low-bit projection kernels, quantization and speculative decoding.
GreenSpace
Primarily investigates GPU spatial partitioning, prefill/decode interference and resource scheduling.
KernelVerdict
Investigates the general mechanism of discovering, testing, tuning and dispatching correct high-performance GPU implementations.

Do not rebuild an inference server.

Do not make speculative decoding a core feature.

Do not make GPU spatial partitioning a core feature.

Existing projects may provide workload shapes, integration examples and lessons from previous measurements.

Reuse existing code only when its license, correctness and relevance have been inspected.

6. Scope and non-goals
6.1 Initial supported scope
Begin with forward-pass, deterministic GPU tensor operations.

Required operation families:
- Vector addition.
- Elementwise activation.
- Fused elementwise computation.
- RMSNorm.
- LayerNorm.
- Softmax.
- SwiGLU.
- RoPE.
- Reduction.
- Selected matrix multiplication.
- Selected fused residual-normalization operations.
Initial tensor types:
- FP32.
- FP16.
- BF16, where actually supported.
Initial backend:
- Triton.
Additional backend:
- CUDA C++, for selected operations and comparisons.
Optional later:
- TileLang.
- Helion.
- CUTLASS.
- External specialized kernel libraries.
6.2 Initially unsupported
Do not initially attempt:
- Entire PyTorch operator coverage.
- Arbitrary Python-to-CUDA compilation.
- General automatic differentiation.
- Complete training infrastructure.
- Distributed multi-GPU kernels.
- Entire LLM serving systems.
- General dynamic graph compilation.
- Arbitrary sparse tensor formats.
- Full attention kernel replacement.
- Large-scale reinforcement learning for code generation.
- Training a kernel-generation foundation model.
- Hardware features unavailable on the actual GPU.
- Universal formal verification of GPU programs.
These may become future extensions.

Do not pretend they are included in the first release.

7. Target development environment
The primary machine is approximately:
- HP Victus laptop.
- AMD Ryzen 7 260 CPU.
- NVIDIA GeForce RTX 5050 Laptop GPU.
- 8 GB dedicated VRAM.
- 24 GB DDR5 system memory.
- Windows 11.
- GPU nominal configured power approximately 80 W, subject to actual device behavior.
The expected CUDA compute capability is 12.0.

Verify this directly through the CUDA runtime.

Do not hard-code GPU specifications solely from marketing documentation.
7.1 Operating system
Investigate the most reliable combination of:
- Native Windows.
- Ubuntu through WSL2.
- Native Linux if available.
Prefer WSL2 for upstream Triton and Linux-based tooling if the installed versions and CUDA environment support it reliably.

Do not automatically remove the user's existing Windows, WSL, Docker or CUDA installations.

Native Windows Triton ports must be clearly identified as separate distributions where applicable.
7.2 CUDA environment
Distinguish:
- NVIDIA driver version.
- CUDA runtime used by PyTorch.
- Installed CUDA toolkit.
- nvcc version.
- Triton compiler version.
- GPU compute capability.
- CUDA library versions.
The CUDA version reported by nvidia-smi is not necessarily the installed CUDA toolkit version.

Verify actual compiler and runtime compatibility using a minimal real GPU program.
7.3 Resource limits
Initial configurable defaults:
- One GPU benchmark worker.
- One active tuning experiment.
- Approximately 1–3 GiB working-memory target for initial tensor suites.
- At least 1 GiB configurable VRAM headroom, with dynamic adjustment.
- Bounded compilation and tuning budgets.
- No remote model API expenditure by default.
These are initial policies, not hard-coded hardware guarantees.

Check free memory before generating large tensors.

Handle out-of-memory failures without repeatedly retrying the same allocation.

Avoid running local LLM inference and GPU performance benchmarks simultaneously.

An LLM using several gigabytes of VRAM can alter available memory, thermal behavior and GPU clocks.
7.4 Laptop benchmarking conditions
Record where available:
- AC versus battery power.
- Windows power mode.
- GPU performance mode.
- Driver version.
- GPU temperature.
- GPU clock.
- Memory clock.
- Power draw.
- Available VRAM.
- Background GPU utilization.
- Display-related GPU activity.
Do not force overclocking, undervolting, unrestricted power limits or clock locking.

These conditions are experimental metadata.

Do not assume the laptop will maintain a single fixed power or frequency.

8. Mandatory preliminary research
Before implementing the main architecture, perform a targeted literature review.
8.1 GPU architecture foundations
Study:
- CUDA execution model.
- Streaming multiprocessors.
- Thread blocks.
- Warps.
- SIMT execution.
- Warp divergence.
- Registers.
- Shared memory.
- Global memory.
- L1 and L2 caches.
- Memory coalescing.
- Shared memory bank conflicts.
- Synchronization.
- Occupancy.
- Instruction-level parallelism.
- Latency hiding.
- Tensor Cores.
- PTX.
- SASS.
- Register spilling.
- Asynchronous memory operations.
- GPU scheduling.
- Kernel launch overhead.
- CUDA streams.
- CUDA events.
- CUDA graphs.
8.2 NVIDIA architecture research
Study the distinctions between:
- Ampere.
- Ada Lovelace.
- Hopper.
- Data-center Blackwell.
- Consumer Blackwell.
Investigate actual target architecture support for:
- Native data types.
- Tensor Core instructions.
- Shared memory limits.
- Warp-level matrix operations.
- TMA-related features.
- Warpgroup operations.
- Architecture-specific PTX.
- Thread-block resource constraints.
Do not assume instructions such as Hopper WGMMA or data-center Blackwell TCGEN5/TMEM paths are available on SM120.

Verify supported operations through official documentation and compilation experiments.
8.3 Required GPU kernel research
KernelBench
https://github.com/ScalingIntelligence/KernelBench

https://proceedings.mlr.press/v267/ouyang25a.html

Study:
- Reference PyTorch tasks.
- Kernel generation workflow.
- Correctness evaluation.
- Speedup evaluation.
- Task complexity levels.
- Iterative generation.
- Evaluation limitations.
KernelBench-Verified
https://github.com/facebookresearch/kernel_bench_verified

Study:
- Stronger correctness verification.
- Input-blind generation.
- Memory efficiency.
- Benchmark integrity.
- Task coverage.
- Anti-shortcut evaluation.
KernelBench-X
https://arxiv.org/abs/2605.04956

Study:
- Failure categories.
- Expanded kernel coverage.
- Evaluation across problem complexities.
KernelFoundry
https://proceedings.mlr.press/v306/wiedemann26a.html

Study:
- Hardware-aware evolutionary search.
- Profiling-guided optimization.
- Candidate selection.
- Search budgets.
- Experimental methodology.
Explicitly identify overlap with our original project proposal.
KernelAgent
https://pytorch.org/blog/kernelagent-hardware-guided-gpu-kernel-optimization-via-multi-agent-orchestration/

Study:
- Hardware feedback.
- Profiling.
- Multi-agent optimization.
- Architectural redesign.
- Correctness gates.
Atrex-Bench and Atrex-Kernel-Agent
https://arxiv.org/abs/2607.14541

Study:
- Production-derived workloads.
- Operator coverage.
- PyTorch fallback detection.
- Hardware roofline evaluation.
- Profile-driven repair.
- Iterative optimization.
Real workload coverage
https://arxiv.org/abs/2609.21058

Study:
- Actual operation coverage.
- Weaknesses in correctness tolerances.
- Evaluation blind spots.
KernelOPT
https://arxiv.org/abs/2609.30059

Study:
- Dispatch-aware optimization.
- Compiler-generated Triton kernels.
- Subgraph integration.
- End-to-end performance verification.
Auto-KForge
https://arxiv.org/abs/2612.15895

Study:
- Capability.
- Correctness.
- Coverage.
- Agentic search.
- Production inference requirements.
Memory and thread safety in generated kernels
https://arxiv.org/abs/2612.06798

Investigate the reported findings and methods.

Determine how they relate to:
- Out-of-bounds accesses.
- Shared memory races.
- Input shape variation.
- Synchronization hazards.
- Runtime correctness checks.
Verify all publication metadata and source availability before incorporating references.
8.4 Existing compiler systems
Study:
- Triton.
- TorchInductor.
- TileLang.
- Helion.
- Luminal.
- TVM and relevant scheduling research.
- CUTLASS.
- NVIDIA cuBLAS.
- NVIDIA cuDNN.
- FlashInfer.
- FlashAttention.
- DeepGEMM.
- Relevant xFormers and vLLM kernels.
Do not attempt to reproduce every system.

Understand their boundaries and reuse established infrastructure where appropriate.
8.5 FlashInfer competition
https://mlsys26.flashinfer.ai/

Study:
- FlashInfer-Bench.
- Operation definitions.
- Workload definitions.
- Evaluation hardware.
- Correctness requirements.
- Performance measurements.
- AI-generated kernel competition methodology.
Use compatible subsets.

Do not attempt Blackwell data-center-specific operations on consumer Blackwell unless supported.
8.6 Autotuning research
Investigate:
- Exhaustive search.
- Grid search.
- Random search.
- Successive halving.
- Coordinate search.
- Evolutionary optimization.
- Bayesian optimization.
- Hardware-aware analytical pruning.
- Learned performance models.
- Transfer learning across tensor shapes.
- Helion's autotuning methods.
- Compiler-level tuning controls.
Do not claim a new search algorithm merely because several established strategies are combined.
8.7 Research documentation
For each important source, record:
- Title.
- Authors.
- Publication date.
- Venue or preprint status.
- Source URL.
- Artifact availability.
- License.
- Hardware evaluated.
- Operation families.
- Correctness methodology.
- Performance methodology.
- Main contribution.
- Limitations.
- Overlap with KernelVerdict.
Maintain docs/RELATED_WORK.md with a feature comparison matrix.

Compare:
- Deterministic candidate generation.
- LLM generation.
- Numerical testing.
- Memory diagnostics.
- Shape coverage.
- Workload coverage.
- Autotuning.
- Hardware profiling.
- Strong baselines.
- Dispatch.
- End-to-end integration.
- Consumer GPU evaluation.
- Reproducibility.
Use this review to refine the actual research scope.

9. Technical architecture
Build a modular monolith.

Conceptual pipeline:
Operation contract
      |
      v
Workload generator
      |
      v
Hardware capability discovery
      |
      v
Candidate generation
      |
      v
Configuration validation
      |
      v
GPU compilation
      |
      v
Correctness testing
      |
      v
Memory and execution diagnostics
      |
      v
Controlled benchmarking
      |
      v
Hardware profiling
      |
      v
Search / repair / optimization
      |
      v
Verified candidate registry
      |
      v
Shape-aware dispatch
      |
      v
Graph integration
      |
      v
Research evidence
Logical subsystems:
1. Operation contract registry.
2. Workload generator.
3. Hardware discovery.
4. Backend interface.
5. Kernel candidate generator.
6. Compiler integration.
7. Trusted correctness harness.
8. Memory diagnostic engine.
9. Benchmark engine.
10. Hardware profiler.
11. Analytical cost model.
12. Autotuning engine.
13. Optional LLM proposal engine.
14. Candidate repair controller.
15. Candidate registry.
16. Dispatch policy.
17. Computation-graph integration.
18. External benchmark adapters.
19. Reporting.
20. Evidence management.
Keep subsystem interfaces typed and independently testable.

Avoid circular dependencies.

10. Technology stack
Core language
Python 3.11 or another version verified compatible with the chosen stack.

Use Python for:
- Experiment orchestration.
- Workload generation.
- Configuration management.
- Numerical validation.
- Search algorithms.
- Benchmark analysis.
- Profiling integration.
- Dispatch policies.
- Reporting.
Use Triton for the primary generated kernel backend.

Use CUDA C++ for selected custom implementations and diagnostic fixtures.

Introduce additional languages only after demonstrating a technical need.
Suggested dependencies
- PyTorch.
- Triton.
- NumPy.
- Pydantic.
- pytest.
- Hypothesis.
- Typer or argparse.
- Rich.
- httpx for optional local model integration.
- psutil.
- NVIDIA's Python NVML bindings where supported.
- Matplotlib.
- pandas or Polars, optional for analysis.
Potential optional dependencies:
- TileLang.
- Helion.
- CUTLASS.
- FlashInfer.
- Optuna or an appropriate search framework.
- scikit-learn for small performance models.
Do not introduce all optional dependencies at once.
NVIDIA tools
Where supported:
- nvidia-smi.
- nvcc.
- Compute Sanitizer.
- Nsight Systems.
- Nsight Compute.
- cuobjdump.
- nvdisasm.
- CUDA runtime APIs.
Check actual tool availability.

Some profiler capabilities may be unavailable or restricted under WSL2 or particular drivers.

Do not treat missing optional profiling support as a failure of the entire core project.

11. Proposed repository architecture
Use the following as a target structure, not a requirement to create every file immediately.
kernel-verdict/
|
|-- AGENTS.md
|-- README.md
|-- LICENSE
|-- CITATION.cff
|-- CONTRIBUTING.md
|-- SECURITY.md
|-- pyproject.toml
|-- .gitignore
|
|-- src/
|   `-- kernelverdict/
|       |-- __init__.py
|       |-- cli.py
|       |-- config.py
|       |-- errors.py
|       |
|       |-- core/
|       |   |-- models.py
|       |   |-- statuses.py
|       |   |-- contracts.py
|       |   |-- workspace.py
|       |   `-- artifacts.py
|       |
|       |-- hardware/
|       |   |-- discovery.py
|       |   |-- capabilities.py
|       |   |-- telemetry.py
|       |   |-- calibration.py
|       |   `-- resource_model.py
|       |
|       |-- operations/
|       |   |-- registry.py
|       |   |-- elementwise.py
|       |   |-- reductions.py
|       |   |-- normalization.py
|       |   |-- softmax.py
|       |   |-- rope.py
|       |   |-- swiglu.py
|       |   `-- matmul.py
|       |
|       |-- workloads/
|       |   |-- schema.py
|       |   |-- generator.py
|       |   |-- distributions.py
|       |   |-- layouts.py
|       |   `-- manifests.py
|       |
|       |-- backends/
|       |   |-- base.py
|       |   |-- eager.py
|       |   |-- inductor.py
|       |   |-- triton.py
|       |   |-- cuda.py
|       |   |-- tilelang.py
|       |   `-- vendor.py
|       |
|       |-- generation/
|       |   |-- templates.py
|       |   |-- candidates.py
|       |   |-- constraints.py
|       |   `-- compiler.py
|       |
|       |-- verification/
|       |   |-- oracle.py
|       |   |-- numerical.py
|       |   |-- invariants.py
|       |   |-- memory.py
|       |   |-- sanitizer.py
|       |   |-- mutation.py
|       |   `-- regression.py
|       |
|       |-- execution/
|       |   |-- worker.py
|       |   |-- isolation.py
|       |   |-- limits.py
|       |   `-- diagnostics.py
|       |
|       |-- benchmarking/
|       |   |-- events.py
|       |   |-- walltime.py
|       |   |-- warmup.py
|       |   |-- cache_policy.py
|       |   |-- statistics.py
|       |   `-- runner.py
|       |
|       |-- profiling/
|       |   |-- torch_profiler.py
|       |   |-- nsight.py
|       |   |-- compiler_metadata.py
|       |   |-- roofline.py
|       |   `-- diagnosis.py
|       |
|       |-- tuning/
|       |   |-- space.py
|       |   |-- grid.py
|       |   |-- random.py
|       |   |-- successive_halving.py
|       |   |-- analytical.py
|       |   |-- surrogate.py
|       |   `-- controller.py
|       |
|       |-- llm/
|       |   |-- provider.py
|       |   |-- local.py
|       |   |-- replay.py
|       |   |-- prompts.py
|       |   `-- repair.py
|       |
|       |-- dispatch/
|       |   |-- fingerprint.py
|       |   |-- registry.py
|       |   |-- cache.py
|       |   |-- guards.py
|       |   `-- selector.py
|       |
|       |-- integration/
|       |   |-- fx.py
|       |   |-- modules.py
|       |   `-- transformer_block.py
|       |
|       |-- adapters/
|       |   |-- kernelbench.py
|       |   |-- flashinfer.py
|       |   `-- external.py
|       |
|       `-- reporting/
|           |-- manifest.py
|           |-- analysis.py
|           |-- plots.py
|           `-- html.py
|
|-- kernels/
|   |-- triton/
|   |-- cuda/
|   |-- reference/
|   `-- mutants/
|
|-- benchmarks/
|   |-- development/
|   |-- validation/
|   |-- evaluation/
|   |-- workload_traces/
|   `-- third_party/
|
|-- experiments/
|   |-- configs/
|   |-- scripts/
|   `-- analysis/
|
|-- configs/
|   |-- default.toml
|   |-- consumer_blackwell.toml
|   `-- safety.toml
|
|-- tests/
|   |-- unit/
|   |-- cpu/
|   |-- gpu/
|   |-- integration/
|   |-- regression/
|   `-- fixtures/
|
|-- scripts/
|-- examples/
|-- docs/
|-- results/
|-- runs/
`-- .github/workflows/