# Traceability to the supplied specification

The original document ends at the proposed directory tree in section 11. Paths below are relative to the repository. “Measured” refers to the named local runs. “Partial” identifies implementation or evidence gaps. Optional technologies remain optional.

| Section | Delivery and evidence | Status |
|---|---|---|
| 0–1 identity, name review, independence | README, docs/RESEARCH_LOG.md, docs/RELATED_WORK.md, pyproject.toml | Implemented. Name checks are discovery only. |
| 2.1–2.3 staged development, reviews, research | scripts/probe.cu, scripts/smoke.py, Git history, DEVELOPMENT_LOG and RESEARCH_LOG | Incremental tests and review notes. No per-feature novelty claims. |
| 2.4 persistent documentation | AGENTS.md, original MASTER_SPEC and all named notes in docs/ | Included |
| 2.5–2.6 completion and blockers | KNOWN_ISSUES, LIMITATIONS and raw failures | Partial for host instrumentation and local model |
| 3, 5, 6.2 engineering boundary | ARCHITECTURE, DECISIONS and LIMITATIONS | Forward single-device scope maintained |
| 4.1.1–3 operation, math, input analysis | contracts.py, workloads.py, dispatch.infer, test_contracts, test_workloads | Eleven supported contracts |
| 4.1.4 device | hardware.py, probe.cu, results/calibration.json | Measured |
| 4.1.5–6 candidates and compilation | space.py, kernels.py, backend.py, native.py, add.cu, tests/test_gpu.py | Both backends exercised |
| 4.1.7–9 numerical, boundary and observable safety | verification.py, gpu and mutation tests, results/mutations.json | Measured, finite scope |
| 4.1.10 CUDA diagnostics | diagnostics.py, results/diagnostic.json and strict.json | Partial. Required checks fail closed. |
| 4.1.11–12 benchmark and search | timing.py, tuning.py, space.py, results/study | Measured |
| 4.1.13 hardware profiling | profiling.py, hardware.py, results/profile.json | Partial. Compiler metadata and telemetry available. CUPTI blocked. |
| 4.1.14–16 rank, exact dispatch, reuse | dispatch.py, evidence.py, test_dispatch, results/after and study/projection | Measured with separate process reuse |
| 4.1.17 integration | integration.Project and graph, tests/test_graph.py | Measured, graph win rejected |
| 4.1.18 evidence | experiments/report.py, results/study, tests/test_study.py | Raw samples, reports and compiler artifacts generated. Binaries local only. |
| 4.2 submissions | external.py, examples/submitted_add.py, add.cu, results/study/submitted and cuda | Both trusted ABIs exercised. Common gates and configuration tests. Tool limits apply. |
| 4.3 research questions | EXPERIMENTS and results | Eight questions addressed, live model and broad coverage unresolved |
| 6.1 operations, dtype and backend scope | NUMERICAL_CONTRACTS, test_gpu.py, benchmarks/evaluation.json | FP32, FP16, BF16 exercised. No Cartesian guarantee. |
| 7.1–7.2 OS and versions | scripts/activate-wsl.sh, environment.txt, hardware discovery | WSL2 tested. No machine changes required for the default policy beyond dependencies. |
| 7.3–7.4 budgets and laptop controls | hardware.budget, cli.py, worker.py, tests/test_hardware.py, per-job telemetry | Single process lock, memory estimate, deadlines. Some power fields unavailable. |
| 8.1–8.2 architecture | HARDWARE_MODEL, probe, resource artifacts and generated PTX | Partial. No exhaustive architecture-specific instruction qualification. |
| 8.3–8.7 literature, systems, contest and tuning | RELATED_WORK, RESEARCH_LOG, adapters.py | Primary records linked, missing metadata marked. External benchmark coverage limited to selected shapes. |
| 9 subsystems 1–10 | contracts, workloads, hardware, backend, space, kernels/native, verification, diagnostics, timing, profiling | Connected. Instrumentation limitations above. |
| 9 subsystems 11–14 | resource estimates, grid/random/analytical/halving, proposals.py, scripts/propose.py, next-trial search | Analytical filters and retry. Live proposal generation unverified. |
| 9 subsystems 15–20 | evidence, dispatch, integration, adapters, experiment reports, raw records | Connected, supported scope only |
| 10–11 stack and structure | Python package, CUDA source, configs in workload JSON and Policy, tests, CLI, CI and research notes | Compact implementation. Directory tree in brief was a proposal. |

## Recheck

Run pytest -q, the commands in README and the serial plan in a new output directory. Check job coverage, diagnostics, reference precision, winner and graph.improved independently. A strict rejection or absent CUDA activity trace remains a blocker for the respective evidence, even when the core numerical suite passes.
