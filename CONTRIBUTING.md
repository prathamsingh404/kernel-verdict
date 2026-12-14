# Contributing

Read AGENTS.md, the master brief and the design notes. Use a fresh environment and run the commands in the README. Keep measurement code independent of candidates. When adding a contract, specify its domain, output layout, precision, exceptional values, comparison rules and supported configuration space. Include an independent oracle, at least one negative test and a non-power-of-two GPU case.

Before submitting, run ruff format --check, ruff check and pytest -q. Record skipped tests separately. Include device, driver, compiler and exact commands for performance changes. Show raw paired samples, failing shapes and integration impact. Review third-party licenses before adding code. Omit private paths, machine identifiers, binary caches and profiling traces from public submissions.
