# Trust and threat model

Use a dedicated account, isolated machine or disposable environment with no credentials for unfamiliar code. Python source can import modules and perform arbitrary I/O. CUDA can corrupt the process, trigger a device fault or disrupt a display. A child process with a timeout contains some failures but provides no security boundary. Never submit arbitrary generated text to the trusted source option. Review dependencies, local cache ownership, writable paths and templates.

JSON proposal lists can only prioritize known choices. Only use a trusted local Ollama server with a local model and cloud disabled. The optional helper does not install, start or download models. It sends only a context string and choices. Check that other processes have released VRAM before measurement.

Checksums detect accidental damage. They provide no authentication against a user able to rewrite the registry. Do not share writable compiler or dispatch caches across trust boundaries. Timeouts are best effort and cannot repair a poisoned device. A hung kernel may require host intervention. After a launch or synchronization fault discard that worker, diagnose the first failing input and do not reuse its outputs.

Output guards can miss out-of-range reads, writes beyond guards, unchanged sentinels and transient mutations. Sanitizers depend on platform support and the tested paths. A strict pass would remain empirical evidence. Generated kernels and third-party code can still be unsafe. Raw traces and compiler artifacts may contain source paths. Inspect them before sharing.
