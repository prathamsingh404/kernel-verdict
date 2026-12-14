# Design decisions

* Linux under WSL2 enabled upstream Triton with the existing host driver. A separate venv and extracted compiler avoid changing the system CUDA installation.
* Matching tensor shapes and storage recipes make masks and resource estimates inspectable. General symbolic shapes, strided output and backward graphs are deferred.
* The reference costs extra memory and GPU time. Keep it out of timing and bound working sets conservatively. Tests include alternate seeds and deliberate numerical traps.
* Dense outputs are mandatory. The initial transposed baseline failures show why the eager path must also be checked.
* Include per-call allocations and Python launch overhead. An optimized preallocated benchmark answers a different question.
* Preserve observed-only and strict decisions under different keys. Host debug policy stays under administrator control.
* Treat new model proposals as data. Explicit local submissions require trust. A model cannot modify the driver, judge or timings via the ordering interface.
* File metadata lookup in every call dominated measured integration. Resolve trusted keys once and expose explicit refresh.
* Keep the high-variance results and the original regression. Declare no universal winner.

* Use explicit CUDA target failures and positive assembly controls for instruction availability. Associate hardware counters with a hash of an actual compiled image.
* Keep the host GPU performance counter policy restricted. A native Windows replay under scoped elevation cleared that separate blocker without a permanent broad grant.
* Time only after verifying teardown of the benchmark's own Ollama session. Log constraints, model digest, calls, token counts, VRAM observations and durations. No model fallback is allowed for a live method request.
* Keep the failed initcheck run and partition its two validation modes when allocation estimates are large. Require separate markers, identical image digests and clean tool summaries.
* Preserve the original promotion rule and historical host timings. Calibrate the host clock on WSL and record CLOCK_MONOTONIC_RAW in new samples. Keep longer-batch replications distinct.
