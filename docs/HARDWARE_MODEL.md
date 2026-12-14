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

## SM120 measurements on the development laptop

[Driver attributes and disassembly](../results/audit/architecture.json) report 20 SMs, 1,536 threads and 65,536 registers per SM, 24 blocks per SM, 102,400 bytes of shared memory per SM and 101,376 bytes opt-in per block. The driver reported BF16, cluster launch and tensor map access support. Use the measured limits in scheduling. A family name alone cannot determine these values.

For the [four-warp projection input](../results/audit/paired/grid/operator/record.json), nvdisasm found eight static LDG.E.128 instructions, four STG.E.128, seven SHFL.BFLY, two BAR.SYNC.DEFER_BLOCKING and one MUFU.RSQ in the emitted normalization image. Static counts describe code, irrespective of how many threads or times each instruction ran. The CUPTI event showed 128 threads, 39 registers per thread and 16 dynamic shared bytes. The [Nsight Systems trace](../results/audit/systems.json) reports the same dynamic allocation and separately records the raw sharedMemoryExecuted field. These fields describe different quantities.

At 128 threads per block, the thread limit permits 12 resident blocks. The simplified register bound is floor(65536 / (128 × 39)) = 13. The smaller limit is 12 blocks or 48 warps, a theoretical occupancy ceiling of 100%. [Native counters](../results/audit/counters.json) measured 95.56% achieved occupancy on a single replay with matching binary and inputs. This value is a warp metric. It says nothing by itself about overall device utilization. The two input arrays and output contain 50,331,648 logical bytes. Nsight counted 33,560,320 DRAM read bytes and 1,837,568 DRAM write bytes. The launch was warm and caches were left intact. The difference alone cannot identify which bytes were cached or written later.

The [PTX probes](../scripts/architecture.py) use CUDA 12.8 ptxas and PTX 8.7. Both sm_120 and sm_120a accepted the tested FP16 mma.sync and two-dimensional tensor map copy. They rejected the tested wgmma and tcgen05.alloc instructions. Control assemblies succeeded for sm_90a and sm_100a respectively. The short syntax probes are never launched. The separate, executed 35×41 by 41×37 products yielded HMMA.16816.F32 and HMMA.16816.F32.BF16 in their actual images. This establishes selected compiler behavior only. See [the PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html) and [Blackwell tuning guidance](https://docs.nvidia.com/cuda/blackwell-tuning-guide/index.html).
