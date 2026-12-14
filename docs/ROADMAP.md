# Milestones

1. Establish sources and prove tiny GPU execution.
2. Probe hardware, telemetry and budgets. Define reproducible contracts and workloads.
3. Implement independent verification and fair measurement. Challenge the harness with faults.
4. Generate Triton and CUDA candidates, constrain resources and run diagnostics.
5. Combine tuning, profiling, evidence and trusted submissions.
6. Guard exact dispatch and compare integrated graphs against strong references.
7. Evaluate workload coverage, search, transfer and regressions. Publish evidence, limitations and instructions.

Advance after reviewing each group against MASTER_SPEC.md. See DEVELOPMENT_LOG.md for decisions and REQUIREMENTS_TRACEABILITY.md for individual outcomes.

## Status at first publication

Milestones 1–3 have CPU and real GPU evidence. Milestone 4 includes observable diagnostics and a strict rejection. Successful hardware sanitization remains blocked. Milestone 5 includes connected search, compiler metadata, submissions and a failed CUPTI trace. Live proposals remain untested. Milestones 6–7 include integrated measurements, raw artifacts and instructions. No graph improvement cleared the gate.

Next work in priority order

1. Repeat strict mode on an administrator-enabled development system and verify each tool with independent positive and negative fixtures.
2. Capture device activities and Nsight counters where available. Reconcile resource estimates with measured occupancy and DRAM traffic.
3. Repeat independent trials across power states and real trace-derived distributions. Compare fixed and routed production costs.
4. Record local model, selection budget, prompt, runtime and token cost before running matched proposal experiments. Expand compatible operation definitions only with explicit contracts.
