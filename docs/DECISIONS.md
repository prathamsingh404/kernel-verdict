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
