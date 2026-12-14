# From tensor to verdict

The package is a Python modular monolith. No database service or GPU RPC server is needed.

1. The console entry point takes a per-user Linux file lock. A bounded child process owns the CUDA context. The serial experiment driver shares the lock. Direct Python calls are the caller's scheduling responsibility.
2. Workload and Policy are immutable. Discovery separates physical SM properties, compiler and library versions, driver and sampled telemetry. A conservative byte estimate gates tensor construction. Workload creation uses its own generator.
3. The contract owns shape, precision and formulas. The independent evaluator expands operations in FP64. Eager and optional full-graph Inductor must also pass. Input tensors are created outside timing. Oracle and timed paths never share output buffers.
4. The finite Config grid names a Python template specialization or CUDA launch configuration. Device limits are hard guards. Optional estimates remove excessive padding or shared memory demand. Model and transfer suggestions reorder this grid. An exception records its gate and leaves the next valid configuration eligible. Out-of-memory or a failed synchronization can terminate the worker.
5. Candidate.run allocates a dense output. The underlying launcher accepts an explicit output view for poisoned storage and boundary tests. The guarded and ordinary path each run on seven input cases twice. Strict mode requires a separate instrumented process for each sanitizer tool.
6. Correct candidates enter interleaved timing, optionally after halving. Compiler information is stored per candidate. Profiling runs separately from measurement. Only the conservative paired comparison to eager can displace the default route. Inductor is a separately measured comparator, never silently substituted.
7. Evidence records contain software, hardware, shape, policy, raw paired measurements, numerical errors and rejected trials. The registry adds a digest and uses atomic replacement. Built-in candidates only. Reuse means re-instantiating an eligible configuration with normal compiler caches. Untrusted binary blobs are never loaded from a run directory by dispatch.
8. The dispatcher checks dtype, stride, offset, alignment modulo 16, dimensions, stream, device, gradient intent and policy. Lookup keys include a package source digest. Each Dispatcher holds up to 128 resolved records. Call refresh() after replacing records. Restart the process after software or hardware changes. Graph experiments include the runtime routing check and downstream GEMM.

## Separation of evidence

A generated configuration can be pruned, rejected or verified under the requested diagnostic policy. Verification is empirical. A verified candidate can still lose on speed. A selected operator can still lose inside a graph. Inspect the policy and trials before interpreting the winner field. A failed required diagnostic cannot promote a candidate. A source submission can win a comparison but cannot populate the built-in dispatch registry.
