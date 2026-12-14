# Observed issues

| Observation | Response |
|---|---|
| Ubuntu default distribution could not attach its disk | Used a functioning WSL2 distribution. No changes to that registration. |
| Initial Triton build could not find Python.h | Install development headers matching the interpreter. |
| PyTorch device properties lacked max_threads_per_block | Query the CUDA driver directly. |
| Original WDDM debugger initialization failure | Resolved on the tested host after administrator enablement. Both tool versions then passed a CUDA probe. The full tests use the CUDA 12.8 tool. See [controls](../results/audit/sanitizer-controls.json). |
| CUPTI_ERROR_INVALID_DEVICE with older bindings | The Torch path remains incompatible here. Preloading the optional CUPTI 13.5 Python subscriber in a fresh worker captured GPU activity, including full graph launches. |
| WSL refused ncu counters even under elevation | Captured actual counters by replaying a pinned built-in Triton binary in native Windows Nsight Compute under scoped elevation. Global counter policy stayed restricted. nsys and nvdisasm are available in the isolated WSL environment. |
| File stat costs roughly 2 ms on this mount | Keep resolved records in memory and refresh after retuning. |
| High run-to-run jitter with display active | Limit claims to the named run and use paired rejection criteria. |
| TensorFloat32 warning and insufficient SM count for max_autotune_gemm | Retain IEEE FP32 and compiler defaults. |
| Transposed eager elementwise outputs failed the ABI | Reproduced and fixed by including contiguous conversion in the operation. |

## Diagnostic and timing recovery

* A large FP32 residual RMSNorm run exceeded the initcheck worker's available budget after several verification cases. Its [incomplete zero-error log](../results/audit/initcheck-budget-rejection.json) failed closed. Splitting guarded and normal checks into distinct instrumented targets kept the full test domain and headroom.
* The original Ollama endpoint was unavailable. Local Windows loopback was reachable through WSL executable interop with the model already installed. Run an idle local server and confirm that `ollama ps` is empty after interruptions. Use the [runbook](GPU_RUNBOOK.md).
* Host perf_counter time ran below CUDA-event time on this WSL instance. The [dual-clock probe](../results/audit/clocks.json) motivated raw monotonic timings. Keep historical samples separate.
* Input and output allocation, display activity, temperature and launch overhead all affect these timings. The 60-call live run had faster medians and failed the variability gate. No threshold was relaxed.
