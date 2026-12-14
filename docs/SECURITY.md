# Trust and threat model

Use a dedicated account, isolated machine or disposable environment with no credentials for unfamiliar code. Python source can import modules and perform arbitrary I/O. CUDA can corrupt the process, trigger a device fault or disrupt a display. A child process with a timeout contains some failures but provides no security boundary. Never submit arbitrary generated text to the trusted source option. Review dependencies, local cache ownership, writable paths and templates.

JSON proposal lists can only prioritize known choices. Only use a trusted local Ollama server with a local model and cloud disabled. The optional helper does not start services or download models. It uses a fixed loopback address and rejects proxy redirects, known cloud models, uninstalled names and busy servers. The integrated client sends device and workload metadata, the seed for generation and names allowed by the search space. No tensor contents or submitted source files enter prompts. Check that other GPU processes are idle. Use the audited local-only server configuration in the [runbook](GPU_RUNBOOK.md). A local server is still a trusted dependency.

Checksums detect accidental damage. They provide no authentication against a user able to rewrite the registry. Do not share writable compiler or dispatch caches across trust boundaries. Timeouts are best effort and cannot repair a poisoned device. A hung kernel may require host intervention. After a launch or synchronization fault discard that worker, diagnose the first failing input and do not reuse its outputs.

Output guards can miss out-of-range reads, writes beyond guards, unchanged sentinels and transient mutations. Sanitizers depend on platform support and the tested paths. A strict pass is empirical evidence for the named inputs and binaries. Generated kernels and third-party code can still be unsafe. Raw traces and compiler artifacts may contain source paths. Inspect them before sharing.

## Local instrumentation

The host CUDA debugger interface and GPU performance counters have separate permission models. The checked-in code makes no registry changes and grants no privileges. Nsight Compute on Windows used per-run administrator access. The global counter setting stayed restricted. Inspect the local scripts, PATH entries, interpreter and launch files before profiling. A digest is useful only when obtained from your own trusted export. No downloaded cubin or external submission belongs in an elevated process. The replay path supports one explicitly reviewed built-in ABI. Do not run the tuner or an untrusted target as administrator.

Keep complete Nsight reports, trace databases and replay directories private. The published summaries omit device UUIDs, launch manifests, arbitrary process metadata and raw machine paths. The identity checks provide local provenance and are not signatures.
