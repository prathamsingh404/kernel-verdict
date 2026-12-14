# Research positioning

Read on 14 December 2026. Links lead to the author lists, dates and original methods. Preprint claims below have not been replicated. A dash means unconfirmed in the reviewed material. Unknown licenses grant no permission to copy. No upstream kernels or benchmark data are vendored.

| Work and public record | Artifact and hardware confirmed | Workload and evaluation | Design consequence and boundary |
|---|---|---|---|
| Ouyang et al., [KernelBench, Can LLMs Write Efficient GPU Kernels?](https://proceedings.mlr.press/v267/ouyang25a.html), ICML 2025 | [repo](https://github.com/ScalingIntelligence/KernelBench), [MIT](https://github.com/ScalingIntelligence/KernelBench/blob/main/LICENSE), [H100, A100, L40S and T4 among tested platforms](https://arxiv.org/html/2502.10517v1) | PyTorch operators, compositions and models. Check outputs then count tasks above a speed threshold. Execution feedback permits retries. | Count all attempts. A few random comparisons miss incomplete writes. |
| Meta, [KernelBench-Verified](https://github.com/facebookresearch/kernel_bench_verified), software repo created June 2026 | MIT | Stronger input isolation, correctness and memory scrutiny of generated solutions | Withhold seeds from proposals. Allocation and mutation deserve separate checks. |
| Wang et al., [KernelBenchX](https://arxiv.org/abs/2605.04956), May 6 2026 preprint | [RTX 5090, RTX 4090, A100, H20, H800 and L20](https://arxiv.org/html/2605.04956v1), code linked by authors | Category-specific semantic and eager speed results for Triton. Difficult fusion and quantization cases. | Report failures by family. Compilation success is insufficient. |
| Wiedemann et al., [KernelFoundry](https://proceedings.mlr.press/v306/wiedemann26a.html), ICML 2026 | [Intel Arc 140V, B580 and RTX A6000](https://arxiv.org/html/2603.12440v1) | Evolution of prompts and kernels with diversity search and template parameters | Direct overlap in hardware-conditioned search. We bound the space and retain rejected trials. No novelty claim. |
| Cheng et al., [KernelAgent](https://pytorch.org/blog/kernelagent-hardware-guided-gpu-kernel-optimization-via-multi-agent-orchestration/), PyTorch March 6 2026 | H100 | Multi-agent redesign, feedback, correctness and compiled comparisons on L1 | Record compiler evidence and compare with Inductor. Different device and budget. |
| Yang et al., [Are LLM-Generated GPU Kernels Production-Ready?](https://arxiv.org/abs/2607.14541), July 16 2026 preprint | Atrex agent announced, [anonymized XPU-A](https://arxiv.org/html/2607.14541v1) | Trace-weighted serving operators, fallback detection and roofline-guided revision | Label eager routing explicitly. Synthetic shapes lack production weights. |
| Agarwal et al., [How Much of a Real Workload Can LLM-Generated GPU Kernels Actually Reach?](https://arxiv.org/abs/2609.21058), September 17 2026 preprint | [Two 80 GB A100s](https://arxiv.org/html/2609.21058v1), evaluation release reported | L1 and recommender operators. Zero outputs can pass absolute thresholds. Projects graph gain. | Add relative norm and small-input checks, measure a graph directly. |
| Poddar et al., [KernelOPT](https://arxiv.org/abs/2609.30059), September 24 2026 preprint | H200 | Compiler artifacts, multi-seed comparisons, model verification and compiled baseline | Dispatch and graph validation already exist. Our scope is explicit small forward graphs. |
| Nayak et al., [Beyond Speedups](https://arxiv.org/abs/2612.15895), December 9 2026 preprint | Auto-KForge described, [B200 SXM](https://arxiv.org/html/2612.15895v1) | Inference contracts, peak-relative performance and shape breadth | Show bandwidth proxy separately from measured latency. One device cannot establish portability. |
| Ibn Ziad et al., [Correct but Unsafe](https://arxiv.org/abs/2612.06798), December 4 2026 preprint | [SM103 and H100 replication](https://arxiv.org/html/2612.06798v1) | Generated CUDA. Reads, races and initialization defects may survive numerical tests and emerge on new inputs. | Vary shapes, preserve sanitizer status and avoid inferring synchronization safety from output. |
| FlashInfer organizers, [MLSys 2026 contest](https://mlsys26.flashinfer.ai/) | [FlashInfer-Bench](https://github.com/flashinfer-ai/flashinfer-bench), Apache-2.0, B200 track | Definitions separate operations from workloads. Correctness and timing of submitted solutions for e.g. MoE and sparse attention. | Import compatible axes only. No contest score or B200 extrapolation. |

## Feature comparison

Y indicates explicit coverage in the reviewed sources or the implementation. ? indicates insufficient evidence. P means partial or conditional. The columns are deterministic templates, language models, numerical checks, memory diagnostics, shapes, workload diversity, tuning, profiling, strong baseline, dispatch, integrated timing, consumer GPU, reproducible artifacts.

| System | Det | LM | Num | Mem | Shape | Work | Tune | Prof | Base | Route | Graph | Consumer | Repro |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| KernelBench | ? | Y | Y | ? | P | Y | P | P | Y | ? | Y | ? | Y |
| Verified | ? | Y | Y | P | P | Y | ? | ? | P | ? | ? | ? | Y |
| KernelBenchX | ? | Y | Y | ? | ? | Y | P | P | P | ? | ? | ? | P |
| KernelFoundry | P | Y | Y | ? | Y | Y | Y | P | P | ? | ? | ? | ? |
| KernelAgent | ? | Y | Y | ? | P | Y | Y | Y | Y | ? | ? | ? | P |
| Atrex | ? | Y | Y | ? | Y | Y | Y | Y | Y | P | ? | ? | P |
| KernelOPT | ? | Y | Y | ? | P | Y | Y | Y | Y | Y | Y | ? | ? |
| KernelVerdict | Y | P | Y | Y | Y | P | Y | Y | Y | Y | Y | Y | Y |

The model ranks existing implementations. Profiling includes CUPTI activity on the operator and graph, with hardware counters on a single native replay. The graph benchmark includes dispatch. Each Y denotes demonstrated support in the stated scope. A paper's public availability does not establish a code license. Where an artifact or license has no explicit label in the table, it remains unconfirmed.

## Infrastructure boundaries

Software snapshots consulted on the same date. License labels reflect repository metadata where available. [Triton](https://github.com/triton-lang/triton) (MIT) supplies block programming and JIT compilation. [TorchInductor](https://docs.pytorch.org/docs/stable/torch.compiler.html) provides graph fusion and library selection. [Helion](https://github.com/pytorch/helion) (BSD-3) raises the abstraction and searches schedules. [TileLang](https://github.com/tile-ai/tilelang) exposes tile scheduling. [Luminal](https://github.com/luminal-ai/luminal) (Apache-2.0) explores graph implementations. [TVM](https://github.com/apache/tvm) (Apache-2.0) separates computation from scheduling. See RESEARCH_LOG for tuning tradeoffs.

[CUTLASS](https://github.com/NVIDIA/cutlass) provides CUDA templates. [cuBLAS](https://docs.nvidia.com/cuda/cublas/) and [cuDNN](https://docs.nvidia.com/deeplearning/cudnn/) are vendor libraries. Torch matmul is a relevant library baseline. [DeepGEMM](https://github.com/deepseek-ai/DeepGEMM) (MIT) targets specialized GEMMs. [FlashAttention](https://github.com/Dao-AILab/flash-attention) (BSD-3), [xFormers](https://github.com/facebookresearch/xformers), [FlashInfer](https://github.com/flashinfer-ai/flashinfer) and [vLLM](https://github.com/vllm-project/vllm) (Apache-2.0 for vLLM) motivate fused inference shapes. None is a drop-in comparison for every operation here. We do not claim equivalent workload coverage.
