# Observed issues

| Observation | Response |
|---|---|
| Ubuntu default distribution could not attach its disk | Used a functioning WSL2 distribution. No changes to that registration. |
| Initial Triton build could not find Python.h | Install development headers matching the interpreter. |
| PyTorch device properties lacked max_threads_per_block | Query the CUDA driver directly. |
| Both tested sanitizer releases failed to initialize WDDM | Strict validation rejects the candidate. See results/diagnostic.json. A host administrator can review NVIDIA debugger requirements or use a supported native Linux setup. |
| CUPTI_ERROR_INVALID_DEVICE | CUDA activity rows were empty. Preserve the reason. CPU traces cannot substitute for GPU counters. |
| ncu, nsys and nvdisasm absent | Compiler PTX, resource metadata, cuobjdump and CUDA events are separate evidence. |
| File stat costs roughly 2 ms on this mount | Keep resolved records in memory and refresh after retuning. |
| High run-to-run jitter with display active | Limit claims to the named run and use paired rejection criteria. |
| TensorFloat32 warning and insufficient SM count for max_autotune_gemm | Retain IEEE FP32 and compiler defaults. |
| Transposed eager elementwise outputs failed the ABI | Reproduced and fixed by including contiguous conversion in the operation. |
