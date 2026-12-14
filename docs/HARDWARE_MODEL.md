# Hardware model and exclusions

[CUDA programming](https://docs.nvidia.com/cuda/cuda-programming-guide/) and the [Blackwell tuning guide](https://docs.nvidia.com/cuda/blackwell-tuning-guide/) distinguish grid, CTA, warp and lane. A resident block occupies registers and shared memory on an SM. Ready warps hide stalls. Higher occupancy can lose to more independent work per thread. Divergent paths waste lanes. Contiguous lanes favor coalesced transactions, while a stride or offset can increase sectors. Cache reuse in L1/L2 makes logical bytes different from DRAM bytes. Shared-memory bank conflicts serialize accesses even when no race exists. Register spills use local memory and can increase traffic.

Parallel reductions require ordered communication. Triton lowers row reductions and tile loads, including any necessary barriers. Independent rows need no cross-block synchronization. Streams order launches, events measure a stream interval, and synchronization exposes asynchronous faults. CUDA graphs may reduce CPU launch cost but change the execution regime. This study uses ordinary launches. A single warp instruction can operate on matrix fragments with mixed precision. Compiler IR, PTX and final device instructions are distinct. Inspect PTX and cubin resources before attributing a speedup to Tensor Cores.

| Family | Example target | Policy |
|---|---|---|
| Ampere | 80 | Check native BF16. Async copy may overlap traffic with compute. |
| Ada | 89 | Recheck resources and compiler code generation. |
| Hopper | 90a | TMA and warpgroup paths require specific descriptors and instruction support. |
| Data-center Blackwell | 100a | Never infer tensor memory or fifth-generation MMA eligibility from a family name. |
| Consumer Blackwell | 120 | Let the installed compiler lower dot, inspect emitted instructions and query block limits. |

See [PTX target notes](https://docs.nvidia.com/cuda/parallel-thread-execution/) and [architecture compatibility](https://docs.nvidia.com/cuda/blackwell-compatibility-guide/). No handwritten WGMMA, TMA or TCGEN5. An absent opcode in one binary does not establish device incapability. An opt-in shared limit is a ceiling, not automatically reserved capacity. Resource estimates are filters only. Register allocation granularity and scheduler effects require additional profiling.
