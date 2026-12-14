# Engineering ledger · 14 December 2026

## Bring-up
Windows host driver 621.40 reported CUDA UMD 13.5. Default Ubuntu failed with Wsl/Service/CreateInstance/MountDisk/HCS/ERROR_PATH_NOT_FOUND. Used the working Backline-QEC WSL2 Ubuntu 24.04 distribution with separate /opt/kernelverdict venv and local toolkit extraction. No driver or system power changes. Commands in README and scripts.

Built scripts/probe.cu with nvcc -arch=native -Xptxas=-v (12.8.93). Device reported RTX 5050 Laptop, 20 SMs, CC 12.0, 1024 threads per block, opt-in shared 101376 bytes. 8 registers, no spills, 41 became 42 after synchronization. This establishes execution only. Compute Sanitizer 12.8 failed with "Failed to initialize WDDM debugger interface. Please run EnableDebuggerInterface.bat as an administrator" and "Device not supported". Next check a newer sanitizer and independent Triton path.

## Review 1 · scope and toolchain
Rechecked the brief through section 11, rules, roadmap, source diff and synchronized probe. Re-ran /tmp/kvprobe. Exact output again. Sanitizer 13.5 reproduced both 12.8 errors on that binary. No timings used. Recorded the scope of prior art and device assumptions in RELATED_WORK, RESEARCH_LOG and HARDWARE_MODEL. Proceed to package installation and masked tail test. Keep administrator-only debugging out of the installation.

## Review 2 · contracts and inputs
Inspected rules, spec, roadmap and diff for hardware.py, contracts.py, workloads.py, tests and smoke.py. Python.h missing from gcc on the first Triton launch. Inspected triton/runtime/build.py and Ubuntu libpython3.12-dev headers. Extracted into venv and set CPATH. python scripts/smoke.py gave exact masked output, 14 registers. Torch lacks max_threads_per_block on this build. Confirmed attribute 1 in cuda.h and queried driver directly. pytest -q passed 17 tests. Compared all eager operators on CUDA at 19×66 FP32 stride two, K=17, to independent double formulas. Peak absolute errors ranged from 1.69e-8 (softmax) to 1.43e-6 (GEMM). No timing comparison yet. Next validate negative controls, then event infrastructure.

## Review 3 · verification and timing
Rechecked documents, verification.py, timing.py, tests, guards, stream synchronization and raw samples. pytest -q gave 28 passes. CUDA eager softmax 43×129 extreme maximum absolute error 1.71e-7. Identical add control 256×1024, five rounds of 50 calls, medians 19.43 vs 40.27 µs. Reversed adjacent permutations, added strict paired and dispersion gates. Eleven rounds of 100 still gave 20.34 vs 33.36 µs, MAD 7.08 and 10.23. Both would be ineligible. Keep allocations in both paths and distrust isolated medians. Next exercise generated configurations.

## Review 4 · native kernels
Re-read rules, plan and scoped spec, reviewed tile loops, masks, zero padding after centering, current stream propagation and ptxas diagnostics. pytest -q passed 43. Generated FP32 stride-two programs at 13×129 (RoPE 130), absolute peaks through 2.07e-5 for SwiGLU. Transposed 35×41 by 41×37 produced maxima 0.000298, 0.498 and 3.802 under extreme inputs in FP32, FP16 and BF16, within relative bounds. PTX showed mma.sync for both 16-bit types. CUDA offset add on a side stream used 12 registers, zero spills, worst absolute error 1.91e-6. No speed conclusions yet. Next capture compiler and profiler evidence and reject diagnostic failures.

## Review 5 · search
Reviewed rules, roadmap, spec and recent compiler, submission and tuning diffs. tests/test_profile.py, test_submission.py and test_tuning.py passed. CUDA softmax 32×512 used 18 registers and no spills. Actual memcheck result in results/diagnostic.json. Three-round halving 128×1024 RMSNorm survivor ~26.50 versus ~17.71 µs eager. A 512×2048 residual RMS trial had eager events 34.37–146.50 µs and four-warp events 23.85–39.88 µs. Correctly withheld promotion due to baseline spread. CUPTI_ERROR_INVALID_DEVICE prevented CUDA activity capture. Label empty traces, keep compiler resources and event measurements. Next guard registration and measure routed projection.

## Review 6 · graph integration
Checked MASTER_SPEC, AGENTS, roadmap, dispatch guards, signatures, timings, errors and graph diff. Tests test_dispatch and test_graph passed. 2048×2048 FP32 residual_rms, 128-column projection, three trials and Inductor. Before optimization two warps gave 108.72 µs against eager 182.66 and Inductor 132.17. Routed graph 2323.16 vs eager 339.62 and Inductor 358.25. Graph relative L2 stayed below 3e-7. 1000 metadata queries on Linux took 2.74 ms total versus 2024 ms on the mount. Moved metadata work to lookup misses. Inductor warned that SM count was insufficient for max_autotune_gemm. Preserve defaults. Next repeat with the installed CLI, then collect shape coverage.

## Installed worker check
At 29eeb6d unset PYTHONPATH and used kvbench doctor, kvbench tune residual_rms --m 2048 --n 2048 --budget 3 --batch 60 --inductor and kvbench graph residual_rms --m 2048 --n 2048 --batch 30 --inductor. Results in results/after. Two warps again won, 129.53 vs 221.19 µs. Routed graph 334.54 vs 374.92 µs eager, 329.34 µs Inductor. Eager and routed MADs 15.58 and 22.40. Failed the conservative graph gate. The separate processes reused the verified configuration. Keep these raw records even if future source hashes change.
