# Traceability to the supplied specification

The original document ends at the proposed directory tree in section 11. Paths below are relative to the repository. “Measured” refers to the named local runs. “Partial” identifies implementation or evidence gaps. Optional technologies remain optional.

| Section | Delivery and evidence | Status |
|---|---|---|
| 0–1 identity, name review, independence | README, docs/RESEARCH_LOG.md, docs/RELATED_WORK.md, pyproject.toml | Implemented. Name checks are discovery only. |
| 2.1–2.3 staged development, reviews, research | scripts/probe.cu, scripts/smoke.py, Git history, DEVELOPMENT_LOG and RESEARCH_LOG | Incremental tests and review notes. No per-feature novelty claims. |
| 2.4 persistent documentation | AGENTS.md, original MASTER_SPEC and all named notes in docs/ | Included |
| 2.5–2.6 completion and blockers | KNOWN_ISSUES, LIMITATIONS and raw failures | Original failures retained. Follow-up evidence in [AUDIT.md](AUDIT.md) covers all three blockers. |
| 3, 5, 6.2 engineering boundary | ARCHITECTURE, DECISIONS and LIMITATIONS | Forward single-device scope maintained |
| 4.1.1–3 operation, math, input analysis | contracts.py, workloads.py, dispatch.infer, test_contracts, test_workloads | Eleven supported contracts |
| 4.1.4 device | hardware.py, probe.cu, results/calibration.json | Measured |
| 4.1.5–6 candidates and compilation | space.py, kernels.py, backend.py, native.py, add.cu, tests/test_gpu.py | Both backends exercised |
| 4.1.7–9 numerical, boundary and observable safety | verification.py, gpu and mutation tests, results/mutations.json | Measured, finite scope |
| 4.1.10 CUDA diagnostics | diagnostics.py, scripts/check_sanitizer.py, results/audit/sanitizer-controls.json, paired and long | All four controls detected, incomplete targets rejected and [14 strict jobs](../results/audit/qualification/README.md) verified. |
| 4.1.11–12 benchmark and search | timing.py, tuning.py, space.py, [evaluation](../results/audit/evaluation/README.md) | 83 trials verified and 13 pruned in 27 jobs |
| 4.1.13 hardware profiling | activity.py, profiling.py, scripts/systems.py and scripts/counters.py | Direct CUPTI and Nsight Systems captured real device activity. One scoped native hardware counter replay. |
| 4.1.14–16 rank, exact dispatch, reuse | dispatch.py, evidence.py, test_dispatch, [installed graph](../results/audit/installed/graph/graph.json) and [mixed shapes](../results/audit/route-study.json) | Separate process reuse passed. Five-call routing lost to eager and fixed. |
| 4.1.17 integration | integration.Project and graph, tests/test_graph.py | Three of four paired projections and the separate installed projection beat eager. No graph win against Inductor. |
| 4.1.18 evidence | experiments/report.py, results/study, results/audit, tests/test_study.py and tests/test_audit.py | Raw samples, reports and compiler artifacts generated. Binaries local only. |
| 4.2 submissions | external.py, examples/submitted_add.py, add.cu, results/study/submitted and cuda | Both trusted ABIs exercised. Common gates and configuration tests. Tool limits apply. |
| 4.3 research questions | EXPERIMENTS and results | Eight questions addressed, including a matched live comparison. Broader production coverage remains open. |
| 6.1 operations, dtype and backend scope | NUMERICAL_CONTRACTS, test_gpu.py, benchmarks/evaluation.json | FP32, FP16, BF16 exercised. No Cartesian guarantee. |
| 7.1–7.2 OS and versions | scripts/activate-wsl.sh, environment.txt, hardware discovery | WSL2 tested. No machine changes required for the default policy beyond dependencies. |
| 7.3–7.4 budgets and laptop controls | hardware.budget, cli.py, worker.py, tests/test_hardware.py, per-job telemetry | Single process lock, memory estimate, deadlines. Some power fields unavailable. |
| 8.1–8.2 architecture | HARDWARE_MODEL, scripts/architecture.py, results/audit/architecture.json | Driver queries, PTX positive and negative controls and executed FP16/BF16 SASS. Finite scope. |
| 8.3–8.7 literature, systems, contest and tuning | RELATED_WORK, RESEARCH_LOG, adapters.py | Primary records linked, missing metadata marked. External benchmark coverage limited to selected shapes. |
| 9 subsystems 1–10 | contracts, workloads, hardware, backend, space, kernels/native, verification, diagnostics, timing, profiling | Connected, including strict sanitizer diagnostics and traces. |
| 9 subsystems 11–14 | resource estimates, grid/random/analytical/halving, proposals.py, scripts/propose.py, next-trial search | Analytical filters and bounded search. Multiple live GPU rankings, recorded unloading and fresh-process graph dispatch. |
| 9 subsystems 15–20 | evidence, dispatch, integration, adapters, experiment reports, raw records | Connected, supported scope only |
| 10–11 stack and structure | Python package, CUDA source, configs in workload JSON and Policy, tests, CLI, CI and research notes | Compact implementation. Directory tree in brief was a proposal. |

## Recheck

Run pytest -q, the commands in README and the serial plan in a new output directory. Check job coverage, diagnostics, reference precision, winner and graph.improved independently. A strict rejection or absent CUDA activity trace remains a blocker for the respective evidence, even when the core numerical suite passes.
