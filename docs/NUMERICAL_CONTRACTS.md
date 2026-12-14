# Numerical contracts

All inputs are finite rank-two tensors on device 0 with identical dtype. Inputs use the same layout recipe. Row count M in 1…65535, width N in 1…8192, optional K in 1…8192. Memory policy usually cuts this space further. Tests establish points only. Layouts are contiguous, one-element offset, inner stride two and transposed backing. Dimensions of one can have equivalent strides. Output is newly allocated dense row-major in the input dtype. No parameter gradients, broadcasting or in-place mutation. FP32 intermediate arithmetic unless specified. FP16 and native BF16 are storage types. Inputs producing overflow or nonfinite references are outside the tested domain.

| Key | Semantics for M×N inputs |
|---|---|
| add | x + y |
| silu | x sigmoid(x) |
| fma | x y + z with no bitwise rounding guarantee |
| swiglu | SiLU(x) y |
| rope | x cos + rotate_half(x) sin with supplied full cosine and sine tensors. First half receives negated second half. N even. |
| sum | Row sum with output M×1 |
| softmax | Subtract row max, exponentiate and divide by row sum |
| layernorm | Subtract row mean then divide by square root of population variance plus 1e-5. No affine transform. |
| rmsnorm | Divide by square root of row mean square plus 1e-5 |
| residual_rms | Apply RMSNorm to the FP32 sum of x and y |
| matmul | M×K by K×N, FP32 accumulation, IEEE inputs for FP32 |

Verification compares each output with independent FP64 expressions. The element bound is floor + r times absolute reference. r is 2e-5, 0.0015 or 0.01 for FP32, FP16 or BF16. Floor is 2e-6 except FP16 uses 1e-7. For sum, GEMM, layernorm and residual_rms the floor is at least 2e-5 times max(1, peak absolute reference) for cancellation. Relative L2 must also stay within 2r when reference peak exceeds 1e-6. Probability rows have a separate unit-sum and nonnegative check. These empirical bounds can reject usable kernels or miss small defects. Repeatability is exact within a test.

Two normal seeds, zero, tiny, clipped extreme, constant and alternating inputs exercise tails, cancellations and shortcut solutions. Cosines and sines always derive from paired angles. Validation compares entire input storage including holes and poisons outputs with NaNs between two guards. Observable corruption is detectable. Reads beyond bounds, transient writes, races and unsynchronized accesses can escape.
