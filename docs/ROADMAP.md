# Milestones

1. Establish sources and prove tiny GPU execution.
2. Probe hardware, telemetry and budgets. Define reproducible contracts and workloads.
3. Implement independent verification and fair measurement. Challenge the harness with faults.
4. Generate Triton and CUDA candidates, constrain resources and run diagnostics.
5. Combine tuning, profiling, evidence and trusted submissions.
6. Guard exact dispatch and compare integrated graphs against strong references.
7. Evaluate workload coverage, search, transfer and regressions. Publish evidence, limitations and instructions.

Advance after reviewing each group against MASTER_SPEC.md. See DEVELOPMENT_LOG.md for decisions and REQUIREMENTS_TRACEABILITY.md for individual outcomes.

## Status on 14 December 2026

The [engineering audit](AUDIT.md) records the recovery of strict diagnostics, device traces, native hardware counters and live local ranking. Three of four paired graph runs qualified against eager. None qualified against Inductor. The original failures remain in the [development log](DEVELOPMENT_LOG.md) and raw records for comparison. The [runbook](GPU_RUNBOOK.md) covers verification and replay.

Status of the original follow-up list

1. Completed. Repeat strict mode on an administrator-enabled development system and verify each tool with independent positive and negative fixtures.
2. Completed for the audited workload. Capture device activities and Nsight counters where available. Reconcile resource estimates with measured occupancy and DRAM traffic.
3. Open research beyond the synthetic matrix. Repeat independent trials across power states and real trace-derived distributions. Compare fixed and routed production costs.
4. Completed for bounded ranking. Record local model, selection budget, prompt, runtime and token cost before running matched proposal experiments. Expand compatible operation definitions only with explicit contracts.
