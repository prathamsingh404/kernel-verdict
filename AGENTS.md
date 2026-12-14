# KernelVerdict engineering rules

Read docs/MASTER_SPEC.md, ROADMAP.md, DEVELOPMENT_LOG.md and the remaining design and evidence notes in docs/ before changing code. Inspect status and local tools. Verify old measurements afresh before relying on them.

* Keep contracts, independent oracles and measurements outside candidate control.
* Fail closed on unsupported scope, invalid output, missing required diagnostics or stale evidence. Treat submissions as trusted local code only.
* Use one GPU worker. Check free memory. Synchronize timings and keep allocations comparable. Preserve failures, raw samples and configuration.
* Review the spec, plan, diff, tests, compiler output, numerical and timing evidence every three to five changes and at subsystem boundaries. Document decisions, blockers and next step. CPU checks cannot establish CUDA correctness.
* Keep private machine identifiers and caches out of Git. Never claim general safety or graph gains from operator tests.
