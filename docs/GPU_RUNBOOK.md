# GPU verification and profiling runbook

Start in a trusted checkout after [installing the project](../README.md#quick-start). Use a new output directory for each experiment. Run one worker at a time on a plugged-in laptop and keep background GPU activity low. The tested system uses Ubuntu 24.04 under WSL2, CUDA 12.8.93, PyTorch 2.9.1+cu128, Triton 3.5.1 and Windows driver 621.40. The driver advertises CUDA 13.5 separately. Newer profiling tools can coexist with the cu128 build.

## Machine checks

```bash
# Only for the existing isolated installation on the audited laptop
source scripts/activate-wsl.sh

kvbench doctor
nvidia-smi
nvcc --version
compute-sanitizer --version
cuobjdump --version
nvdisasm --version
nsys --version
ncu --version
python scripts/smoke.py
```

Other installations should use their own virtual environment and put the chosen toolkit on PATH. A host compiler and Python development headers are needed. CUDA C++ uses nvcc and needs cuobjdump for strict image comparison. WSL uses the Windows GPU driver. The [activation script](../scripts/activate-wsl.sh) adjusts only the current shell for the existing /opt/kernelverdict directory. See [CUDA on WSL](https://docs.nvidia.com/cuda/wsl-user-guide/).

## Prove the diagnostic tools work

```bash
nvcc -arch=native -lineinfo scripts/probe.cu -o /tmp/kvprobe
compute-sanitizer --tool memcheck --error-exitcode 42 /tmp/kvprobe
python scripts/check_sanitizer.py
kvbench tune add --m 9 --n 257 --layout stride --seed 103 \
    --strict --budget 1 --seconds 600 --out runs/strict-probe
```

The probe prints a computed value of 42 and should exit normally. The control script compiles a [clean control and four deliberately faulty kernels](../tests/fixtures/diagnostics.cu). For each fault, it checks for the intended diagnostic and the configured nonzero exit code 42. Run only on a development machine. The script updates `runs/sanitizer-controls.json`. See the [recorded controls](../results/audit/sanitizer-controls.json).

| Checker | Deliberate control |
|---|---|
| memcheck | Misaligned global load within an allocation |
| initcheck | Uninitialized global memory read |
| racecheck | Conflicting shared-memory accesses |
| synccheck | Invalid synchronization mask |

After the clean probe failed on WDDM, an administrator enabled NVIDIA's debugger interface on the audited laptop using the setting from the official Windows Compute Sanitizer helper. The DWORD `EnableInterface` under `HKLM\SOFTWARE\NVIDIA Corporation\GPUDebugger` had been absent and was set to 1. This machine-wide setting persists independently of the project. KernelVerdict never writes it. Consult [Compute Sanitizer](https://docs.nvidia.com/compute-sanitizer/ComputeSanitizer/) and local administrator policy before changing another machine. Reverting the change may bring back the initial rejection. Windows performance counter permissions are separate and remained restricted.

Each tool runs a fresh instrumented Python process with Torch allocator caching disabled. Each target verifies all seven cases twice per output mode, then confirms the GPU image hashes. The tool log is separate from target output. Acceptance requires a clean summary, zero exit status and a marker for the expected tool, phase, image and workload. For estimates of 768 MiB or more, initcheck runs the guarded and ordinary paths in separate processes to bound observed memory growth. Both must complete. The 1 GiB reserve remains in force.

## Collect GPU activity

```bash
python -m pip install -e '.[profile]'
export TORCHINDUCTOR_COMPILE_THREADS=1
kvbench tune residual_rms --m 2048 --n 2048 --budget 2 --batch 300 \
    --repeats 31 --strict --profile --inductor --seconds 1200 \
    --out runs/inspection --cache runs/inspection-cache
kvbench graph residual_rms --m 2048 --n 2048 --batch 300 --repeats 31 \
    --strict --profile --inductor --seconds 900 \
    --out runs/inspection-graph --cache runs/inspection-cache
python scripts/check_clocks.py runs/clock-check.json
```

The profile extra pins cupti-python 13.5.0, tested with CUPTI 13.5.76. The CLI resolves the binding before importing Torch. The original Torch profiler on this machine returned CUPTI_ERROR_INVALID_DEVICE. Without the extra, the worker attempts Torch profiling and checks for actual CUDA events. The direct CUPTI path rejects empty data, invalid timestamps, callback errors and dropped records.

One invocation of each implementation is profiled after paired timings. Inspect `timings.<name>.activity.events`, or open a local Chrome trace in a trusted viewer. Graph traces use a separate `graph-traces` directory. Each trace has its own time origin. CUDA events span stream intervals, which can include idle gaps. Host measurements include waiting and launch overhead. On this WSL installation, long synchronized intervals measured with CLOCK_MONOTONIC_RAW agreed much better with CUDA than perf_counter did. See [calibration](../results/audit/clocks.json).

## Use an installed local model

Use an idle Ollama server on loopback port 11434 and a local model with sufficient VRAM left for the desktop. The project never pulls weights or starts a server. For an optional Windows server, use a separate PowerShell terminal only if Ollama is not already listening.

```powershell
$env:OLLAMA_NO_CLOUD = '1'
$env:OLLAMA_HOST = '127.0.0.1:11434'
$env:OLLAMA_CONTEXT_LENGTH = '2048'
$env:OLLAMA_NUM_PARALLEL = '1'
ollama serve
```

Use `ollama list` to identify an installed tag. Pick a model that accepts structured output with thinking disabled. From WSL, the Windows bridge needs `python.exe` accessible on PATH. It uses `wslpath` and an isolated Python standard-library client. No network-facing listener or port forwarding is necessary. For a Linux server, omit `--ollama-host windows`.

```bash
export LOCAL_MODEL='replace-with-an-installed-tag'
kvbench tune residual_rms --m 2048 --n 2048 --method llm \
    --model "$LOCAL_MODEL" --ollama-host windows --budget 2 \
    --profile --strict --inductor --batch 300 --repeats 31 \
    --seconds 1200 --out runs/live --cache runs/live-cache
kvbench graph residual_rms --m 2048 --n 2048 --strict --inductor \
    --profile --batch 300 --repeats 31 --seconds 900 \
    --out runs/live-graph --cache runs/live-cache
```

A subprocess discovers the device and eligible search space and exits. Inference receives operation metadata, device properties and admissible names. The model chooses one item per request. The next request excludes earlier choices. The client validates each reply as data, confirms local residency and model digest, requests unloading and waits for an empty model list. Only then can the benchmark worker import Torch and allocate inputs. It refuses to evict a model loaded before the experiment. Incorrect IDs, unexpected replies or unconfirmed unloading abort the experiment.

Inspect `proposal.json` for prompts, options, choices, token counts, durations and GPU residency. Ollama durations are in nanoseconds. Worker time includes model and hardware preflight costs. The [standalone helper](../scripts/propose.py) writes a replay order. Using `--order` never generates a new ranking. After an interruption, check `ollama ps` because a hard kill can interrupt cleanup. Stop any temporary server you started with Ctrl+C when done.

## Compare methods and qualify all backends

```bash
python experiments/paired.py runs/pair60 --model "$LOCAL_MODEL" --ollama-host windows
python experiments/paired.py runs/pair300 --batch 300 --model "$LOCAL_MODEL" --ollama-host windows
python experiments/paired.py runs/pair300 --batch 300 --check-only
python experiments/run.py benchmarks/qualification.json runs/qualification --trusted-sources
python experiments/report.py benchmarks/qualification.json runs/qualification
python experiments/check_matrix.py benchmarks/qualification.json runs/qualification
```

Inspect the [qualification plan](../benchmarks/qualification.json) and two bundled implementations before enabling them. The plan runs one configuration per operation, a native CUDA add and two submitted implementations. The scripts execute trusted sources with your privileges.

The [paired experiment](../experiments/paired.py) uses separate worker processes, cache directories and a fresh graph seed. Both methods get two candidates and the same timeout. The 60-call experiment runs the model first. The 300-call experiment reverses the order. Equal trial counts do not equalize elapsed time. The checker recomputes acceptance, verifies matching scopes and checks which route the graph ran. An honest eager fallback is a valid result.

## Timeline and instruction inspection

Use a local run from this checkout and its own cache. The Systems test requires a promoted built-in projection operator. It exits if eager won or the device, code or route changed.

```bash
python scripts/systems.py runs/inspection runs/inspection-cache runs/system-trace
python scripts/architecture.py runs/inspection runs/architecture.json
```

The [Systems launcher](../scripts/systems.py) profiles one eager and one routed projection after warmup with CUDA and NVTX enabled. CPU sampling and context-switch tracing are disabled. Both ranges end after synchronization. The summary lists actual launches and numerical errors. See [Nsight Systems CLI](https://docs.nvidia.com/nsight-systems/UserGuide/index.html). Keep reports and SQLite exports private because they can include process and machine metadata.

The [architecture probe](../scripts/architecture.py) queries driver attributes, checks each Triton image digest and disassembles it with nvdisasm. It executes FP16 and BF16 transposed matrix products against the reference. Opcode counts are static. The separate PTX probes use positive controls to distinguish invalid syntax from unsupported targets. These probes are only assembled and are never loaded onto the device.

## Hardware counters

Windows denied performance counters to WSL. A single native, elevated Nsight Compute invocation on the audited machine worked with the administrator-only policy intact. Replay supports dense FP32 residual_rms with N greater than one, a verified built-in Triton candidate and a matching CUPTI event. It checks the launch ABI, grid, block, shared memory, absence of scratch allocations, source digest, local cubin and reference output. It pins both inputs and the physical GPU identity.

```bash
# WSL prints the launch manifest digest
python scripts/export_replay.py runs/inspection runs/replay --candidate triton-2048-4-1
```

Use an inspected local checkout accessible to Windows. From the checkout in Windows PowerShell, run a plain replay first. Substitute the actual digest and path of a verified NVIDIA executable. Use only privileges permitted by the machine owner for profiling. Never run a replay supplied by someone else. The digest only pins the input you chose.

```powershell
$pin = 'replace-with-the-printed-sha256'
$profiler = (Get-Command ncu.exe).Source
python.exe -I -S scripts/replay.py runs/replay $pin
python.exe -I -S scripts/counters.py runs/replay $pin --ncu $profiler
```

Both complete outputs must match the original WSL bytes. Nsight skips the first launch and measures the second without clock locking or forced cache flushing. The parser requires one matching row with the expected units. `counters.json` contains the portable summary. Keep `launch.json`, inputs, binaries and raw CSV private. Logical throughput differs from measured DRAM bandwidth. Do not substitute an instrumented launch for paired timing. See [counter permissions](https://developer.nvidia.com/ERR_NVGPUCTRPERM) and [the profiling guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/).

## Interpreting failures

* Tune exit code 2 means no candidate verified. Exit 3 flags a missing requested comparison or profile. Invalid model requests, a busy lock or an expired budget stop the worker. A partial record without a winner is incomplete.
* A verified implementation can lose on speed, variation or paired consistency. Examine event and host samples separately.
* A strict hit requires matching shape, layout, alignment, hardware, software, package hash, image hashes and tool evidence. First use reconstructs the specialization with scratch data. Retune locally after changing versions.
* If memory pressure requires a smaller workload, record the new scope. Keep the headroom and all verification cases intact.

## Check the installed wheel

Use the existing Linux GPU dependencies with the profile extra installed. Check `LOCAL_MODEL` and the Windows loopback bridge first as described above. The following test installs into a fresh directory and runs outside the checkout. Set the Triton cache for this installation before tuning. Use the same environment and cache for graph testing and replay export.

```bash
repo="$PWD"
work=$(mktemp -d)
python -m pip wheel --no-deps . -w "$work/wheels"
python -m pip install --no-deps --target "$work/pkg" "$work"/wheels/*.whl
export PYTHONPATH="$work/pkg"
export TRITON_CACHE_DIR="$work/triton"
cd "$work"
cli="$work/pkg/bin/kvbench"
"$cli" doctor
common=(residual_rms --m 2048 --n 2048 --strict --profile --inductor
        --batch 300 --repeats 31 --cache "$work/cache")
"$cli" tune "${common[@]}" --method llm --budget 1 --model "$LOCAL_MODEL" \
    --ollama-host windows --seconds 900 --out "$work/operator"
"$cli" graph "${common[@]}" --seconds 600 --out "$work/graph"
python "$repo/scripts/export_replay.py" "$work/operator" "$repo/runs/wheel-replay"
cd "$repo"
```

Export defaults to the selected candidate. On eager fallback, inspect the trial and supply a verified candidate explicitly if the goal is to test replay. Follow the Windows replay instructions above with the new folder and printed digest. Set up another shell before switching back to an editable install.

On the audited machine a shared cache served a binary containing the checkout's debug path during wheel export. The exporter rejected it. If that happens, try a new empty `TRITON_CACHE_DIR` with the original installation path, toolchain and package. If the image still differs, rerun qualification using the intended environment. Never edit a digest to force a match.
