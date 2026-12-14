# Engineering ledger · 14 December 2026

## Bring-up
Windows host driver 621.40 reported CUDA UMD 13.5. Default Ubuntu failed with Wsl/Service/CreateInstance/MountDisk/HCS/ERROR_PATH_NOT_FOUND. Used the working Backline-QEC WSL2 Ubuntu 24.04 distribution with separate /opt/kernelverdict venv and local toolkit extraction. No driver or system power changes. Commands in README and scripts.

Built scripts/probe.cu with nvcc -arch=native -Xptxas=-v (12.8.93). Device reported RTX 5050 Laptop, 20 SMs, CC 12.0, 1024 threads per block, opt-in shared 101376 bytes. 8 registers, no spills, 41 became 42 after synchronization. This establishes execution only. Compute Sanitizer 12.8 failed with "Failed to initialize WDDM debugger interface. Please run EnableDebuggerInterface.bat as an administrator" and "Device not supported". Next check a newer sanitizer and independent Triton path.

## Review 1 · scope and toolchain
Rechecked the brief through section 11, rules, roadmap, source diff and synchronized probe. Re-ran /tmp/kvprobe. Exact output again. Sanitizer 13.5 reproduced both 12.8 errors on that binary. No timings used. Recorded the scope of prior art and device assumptions in RELATED_WORK, RESEARCH_LOG and HARDWARE_MODEL. Proceed to package installation and masked tail test. Keep administrator-only debugging out of the installation.
