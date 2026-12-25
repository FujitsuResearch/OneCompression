# onecompBLAS

Experimental independent CPU batched matrix multiplication library. No Python or onecomp
installation is required.

## Build and test

```sh
cmake -S . -B build -DONECOMPBLAS_ARCH=generic
cmake --build build
ctest --test-dir build --output-on-failure
cmake --install build --prefix /path/to/install
```

## CPU and build requirements

Select `ONECOMPBLAS_ARCH` at build time:

| Backend | CPU requirements |
| --- | --- |
| `generic` | Compiler target baseline; no backend-specific SIMD requirement |
| `sve` | AArch64 CPU supporting the configured `ONECOMPBLAS_SVE_ARCH` |
| `avx2` | AVX2, FMA, and F16C |
| `avx512` | AVX-512F, AVX-512 VNNI, FMA, and F16C |

The SVE target defaults to `armv8.2-a+sve`. For SVE2, set
`-DONECOMPBLAS_SVE_ARCH=armv8.5-a+sve2`; for SVE2 with BF16, use
`-DONECOMPBLAS_SVE_ARCH=armv8.5-a+sve2+bf16`. Compiler flags or optional
kernels can impose additional CPU requirements.

For packed DBF and GPTQ4 linear operations, FP32 is supported on all backends.
FP16 requires SVE2 on SVE, while BF16 requires SVE2 and SVE BF16; both are
supported on AVX2 and AVX-512. These requirements describe the quantized
linear operation; dense GEMM type combinations are described below.

Only run a build on a CPU supporting its configured target. Unsupported CPUs
may encounter illegal instructions; there is no general runtime feature
check or automatic fallback. The Linux SVE BF16 `auto` mode performs a
limited check for BF16 GEMM, but does not make the entire binary safe on an
incompatible CPU. This experimental library is provided without a guarantee
of correct operation, even on CPUs meeting these requirements.

An OpenMP-capable C++ compiler and runtime are required. Linux AVX-512 builds
also require the libnuma development headers and library. Set
`BUILD_SHARED_LIBS=ON` for a shared library.

The AVX-512 GEMM microkernel uses local SIMD values and masks; register
allocation is determined by the compiler. Its FP32 and FP64 multiply-accumulate
and INT8 dot-product operations use inline assembly. INT8 normally uses
AVX-512 VNNI with signed-input correction. Compiling with
`-DCMAKE_CXX_FLAGS="-mavxvnniint8 -DONECOMPBLAS_EXPERIMENTAL_AVXVNNIINT8"`
enables an experimental direct signed INT8 dot-product path using two 256-bit
AVX-VNNI-INT8 operations. This path has been compiled but not yet tested on a
supporting CPU; it additionally requires compiler and CPU support for both
AVX-512 VNNI and AVX-VNNI-INT8. CPU features are not detected at runtime.
With `-DONECOMPBLAS_AVX512_INLINE_ASM=ON` (off by default), complete floating-point
4-vector by 5-column tiles use an experimental assembly K loop that holds all
20 accumulators in ZMM registers. Packing, the C update, partial tiles and INT8
are unchanged. The loop also applies to FP16/BF16 inputs expanded to FP32.
Consumers linking the static library manually must also link the OpenMP runtime
(for example with `-fopenmp` when using GCC), and `-lnuma` for Linux AVX-512 builds.

AVX2 builds require AVX2, FMA and F16C, but do not require AVX-512 or VNNI:

```sh
cmake -S . -B build-avx2 -DONECOMPBLAS_ARCH=avx2 -DCMAKE_BUILD_TYPE=Release
cmake --build build-avx2
ctest --test-dir build-avx2 --output-on-failure
```

This backend uses 256-bit FMA operations with the common register-emulation
packing and kernel framework. It is a compatibility implementation rather than
a register-tuned AVX2 microkernel. Inactive tail lanes are not evaluated.
INT8 uses the common signed dot-product implementation without requiring VNNI.
AVX2 and FMA are separate CPU features; both are required by this build.

### Validation example

On 2026-12-11, Linux SVE2+BF16 and x86 AVX2 shared builds were tested with
GCC 13.3, PyTorch 2.11 CPU, and vLLM 0.21 CPU. On each build, the PyTorch
and vLLM layer integration tests passed (23 tests). This did not test
generation with a complete model and does not certify other CPUs.

## Fixed blocking

In the private-buffer path, each worker packs one B tile and reuses it across
its A tiles. In the shared-A path, the group packs each A tile cooperatively
and reuses it across the columns assigned to its workers. Full five-column
microkernel panels are divided evenly among the workers; the remaining columns
are divided among the workers by rows and computed using private buffers.
C is scaled once per tile before accumulating K blocks. This division is
inspired by the [Fugaku GEMM tuning presentation](https://hpc-phys.kek.jp/workshop/workshop201203/takeshige_201203.pdf);
AVX-512 systems do not necessarily share L2 between cores. Temporary storage is
bounded by the block sizes, independent of matrix dimensions and batch count. Floating-point rounding
can differ from an unblocked GEMM because partial sums are combined per K block.

The default M/N/K blocks are 32/5/64 for generic, 128/128/128 for AVX2, 512/512/512 for AVX-512,
and 64/5/64 for SVE. The packed A and B blocks are intended for L2; the microkernel works
on up to 4 SIMD rows of A and 5 columns of B at a time for L1 reuse.
In the worst case, the default FP64 A and B buffers total 18,944 bytes for
generic, 262,144 bytes for AVX2, 4,194,304 bytes for AVX-512, and 35,328 bytes for SVE per worker.
Buffer sizes do not guarantee cache
residency: C, input data, associativity and other activity also consume cache.
The SVE block dimensions are fixed in elements; the kernels still use the CPU's
actual SVE vector length. Other CPUs may need different settings.

Override the fixed sizes at configuration time, for example:

```sh
cmake -S . -B build -DONECOMPBLAS_ARCH=sve \
  -DONECOMPBLAS_BLOCK_M=64 -DONECOMPBLAS_BLOCK_N=5 -DONECOMPBLAS_BLOCK_K=64
```

Each block size must be between 1 and 4096; K must be a multiple of 4 for
INT8 packing. CMake caches these settings, so an existing build retains its
previous block sizes until they are explicitly changed or the cache is reset.
The per-worker buffer bound in bytes is
`(min(M, BLOCK_M) + min(N, BLOCK_N)) * ceil(min(K, BLOCK_K)/pack) * sizeof(compute)`,
where `pack` is 4 for INT8, 2 for SVE FP16 or BF16 with FP32 computation, and 1 for other
floating-point inputs, including AVX2/AVX-512 FP16/BF16 expanded to FP32. The dimensions
are fixed at build time except for BF16 GEMM in the `auto` mode described below.
The opt-in SVE BFMMLA GEMM path instead pads M and N to pairs and K to groups
of four. With `m = min(M, BLOCK_M)`, `n = min(N, BLOCK_N)`, and
`k = min(K, BLOCK_K)`, it allocates
`(4*ceil(m/2)*ceil(k/4) + 4*ceil(n/2)*ceil(k/4) +
4*ceil(m/2)*max(5, ceil(n/2))) * sizeof(float)` bytes per worker for
packed A, B and C.
With experimental `ONECOMPBLAS_BFMMLA_REUSE_C=ON` and K exceeding BLOCK_K,
FP32 output retains packed C for the worker's entire row partition instead of
one M block. A conservative per-worker upper bound for packed C is
`4 * (floor(M/BLOCK_M)*ceil(BLOCK_M/2) + ceil((M%BLOCK_M)/2)) *
max(5, ceil(n/2)) * sizeof(float)` bytes. BF16 output still uses at most
one M block of packed C. Workspace allocation failure is reported as
`ONECOMPBLAS_ALLOC_FAILED`.
FP16 or BF16 output with FP32 computation additionally uses at most
`min(M, BLOCK_M) * min(N, BLOCK_N) * sizeof(float)` bytes per worker for
the FP32 output tile. The shared-A path may additionally allocate a private
A buffer per worker for the remaining columns.

## Threading

The library uses OpenMP to partition each output matrix across rows and, when
needed, columns, prioritizing the longer dimension. Batch entries are processed
sequentially. Set `OMP_NUM_THREADS` to control the maximum number of workers; the OpenMP runtime
may use fewer. Calls made inside an existing OpenMP parallel region use one
worker to avoid nested parallelism. B packing buffers are private to each
worker; A buffers are either private or shared within a group as described
below. Inputs must not overlap the output matrix during an operation.

On Linux AVX-512 builds, when OpenMP binding is enabled, workers with places
entirely within the same NUMA node are grouped, with large nodes divided into
balanced subgroups to limit synchronization costs. The maximum group size is
the build-time `ONECOMPBLAS_NUMA_GROUP_SIZE` (default 8, range 1-4096); tune it
for the target machine. A size of 1 disables shared-A execution.
When M is at least the number of workers and N provides at least five columns
per worker in the largest group, each group cooperatively packs and shares an
A tile; rows are divided among groups and five-column panels among workers in a group.
Narrow or small matrices, a single worker, and zero-product operations use
private buffers.
If binding is disabled, any worker has no place, or a place spans NUMA nodes,
the original thread ordering and private buffers are used. If workers share
an OpenMP place, private buffers are also used to avoid oversubscribed group
barriers. Shared-A barriers spin with periodic yields during a call. Other
backends retain the original ordering and private buffers. The library does
not change CPU affinity or memory policy; use OpenMP places and, if desired,
`numactl` to set them externally.
For example, after selecting one logical CPU per physical core for the machine:

```sh
OMP_NUM_THREADS=64 OMP_PLACES=cores OMP_PROC_BIND=close \
  numactl --physcpubind=0-63 ./application
```

CPU numbering and the appropriate core list vary by machine. Existing memory
policy and allocator reuse can affect buffer locality. If a bound CPU's NUMA
node cannot be determined, the call returns `ONECOMPBLAS_NOT_SUPPORTED`.

Linux SVE builds can opt into this grouped execution with
`-DONECOMPBLAS_SVE_SHARED_A=ON` (requires libnuma). Workers are grouped by both
NUMA node and CPU model, read from Linux `midr_el1` sysfs files; unavailable
topology returns `ONECOMPBLAS_NOT_SUPPORTED` when binding is enabled.
Places spanning CPU models use private buffers. This option is off by default.
On DGX Spark, `-DONECOMPBLAS_NUMA_GROUP_SIZE=10` creates one ten-worker group
per model when all twenty CPUs are individually bound. For the verified CPU
numbering on `dgxspark-14`, use:

```sh
OMP_NUM_THREADS=20 OMP_PROC_BIND=close \
  OMP_PLACES='{0},{1},{2},{3},{4},{10},{11},{12},{13},{14},{5},{6},{7},{8},{9},{15},{16},{17},{18},{19}' \
  ./application
```

Verify CPU models and numbering on other nodes before reusing this list.
Each group owns rows in proportion to its worker count, not CPU speed; a
ten-worker group requires N >= 50 to share A. Narrower GEMMs retain private
packing. The option does not change the separate quantized-linear scheduler.

### DGX Spark FP32 tuning

For the measured 1024-2048 square FP32 GEMMs on `dgxspark-14`, using only the
ten Cortex-X925 CPUs was faster than evenly distributing work across all
twenty heterogeneous CPUs. Private packing also outperformed the tested
shared-A, shared-B, and retained-B-panel variants overall. These are
machine/workload-specific results, not a change to the SVE defaults.

For large square FP32 GEMMs, the tested fixed-block build is:

```sh
cmake -S onecompBLAS -B build-spark-fp32 -DCMAKE_BUILD_TYPE=Release \
  -DONECOMPBLAS_ARCH=sve -DONECOMPBLAS_SVE_ARCH=armv8.5-a+sve2+bf16 \
  -DONECOMPBLAS_BLOCK_M=256 -DONECOMPBLAS_BLOCK_N=256 -DONECOMPBLAS_BLOCK_K=256 \
  -DONECOMPBLAS_SVE_SHARED_A=OFF
cmake --build build-spark-fp32 -j
OMP_NUM_THREADS=10 OMP_DYNAMIC=FALSE OMP_PROC_BIND=close \
  OMP_PLACES='{5},{6},{7},{8},{9},{15},{16},{17},{18},{19}' \
  OMP_WAIT_POLICY=PASSIVE GOMP_SPINCOUNT=0 ./application
```

In the private path, each packed B panel is reused across the worker's row
tiles. Increasing N to cover the worker's assigned columns avoids repacking
A for additional column blocks: a 2048-square GEMM on ten workers assigns at
most 205 columns per worker, which fits in N=256 but needs two blocks at
N=128. This still duplicates A packing across workers, but avoids group
barriers. A 256/128/128 build remains competitive for smaller or narrow
GEMMs; 256/32/512 did not consistently improve the N=32 case in repeated
measurements. No shape-dependent build selection or CPU affinity is applied
automatically, and these FP32 results do not establish the best settings
for FP16/BF16, quantized linear operations, or GH200.

## API

The C API is declared in `include/onecompblas/onecompblas.h` and can also be
called from C++. It is experimental; an ABI compatibility policy has not yet
been specified.

All three functions return `onecompblasStatus_t`:

| Status | Meaning |
| --- | --- |
| `ONECOMPBLAS_SUCCESS` | The operation completed, including a valid no-work case. |
| `ONECOMPBLAS_INVALID_VALUE` | An argument, checked pointer, size, or dimension is invalid. |
| `ONECOMPBLAS_NOT_SUPPORTED` | The type combination or required execution capability is unavailable. |
| `ONECOMPBLAS_ALLOC_FAILED` | Workspace allocation failed or its requested size was too large. |

The caller must supply valid, sufficiently sized buffers with appropriate
alignment. The API does not verify actual buffer allocation sizes or detect
overlapping buffers.

### Batched GEMM

`onecompblasGemmBatchedEx` and `onecompblasGemmBatchedExCompute` use
column-major matrices and compute
`C[i] = alpha * op(A[i]) * op(B[i]) + beta * C[i]` for each batch entry.

- `transa` and `transb` select `ONECOMPBLAS_OP_N`, `ONECOMPBLAS_OP_T`, or
  `ONECOMPBLAS_OP_C`; C is equivalent to T for the supported real types.
- `m`, `n`, and `k` are the dimensions of `op(A)` `[m, k]`, `op(B)` `[k, n]`,
  and `C` `[m, n]`. They and `batch_count` must be nonnegative.
- `A`, `B`, and `C` are arrays of `batch_count` matrix pointers. Input buffers
  must not overlap output buffers. `atype`, `btype`, and `ctype` describe the
  respective matrix elements.
- `lda >= max(1, m)` for non-transposed A and `max(1, k)` otherwise.
  `ldb >= max(1, k)` for non-transposed B and `max(1, n)` otherwise.
  `ldc >= max(1, m)`. Leading dimensions are measured in elements.
- `alpha` and `beta` point to scalars of `ctype` for
  `onecompblasGemmBatchedEx`, or `compute_type` for the Compute variant.
  When `beta == 0`, C need not be initialized. When `k == 0` or `alpha == 0`,
  A and B may be null.
- If `m`, `n`, or `batch_count` is zero, no matrices or scalars are accessed,
  but dimensions, leading dimensions, and type combinations are still checked.
  Otherwise, `alpha`, `beta`, C and each C matrix pointer are required; A and B
  and their matrix pointers are required unless `k == 0` or `alpha == 0`.

The supported combinations are:

| A and B | C | Scalar and compute type | Backend | API |
| --- | --- | --- | --- | --- |
| FP32 | FP32 | FP32 | All | Both |
| FP64 | FP64 | FP64 | All | Both |
| INT8 | INT32 | INT32 | All | Both |
| FP16 | FP16 | FP16 | SVE | Both |
| FP16 | FP32 | FP32 | SVE2, AVX2, AVX-512 | Both |
| FP16 | FP16 | FP32 | SVE2, AVX2, AVX-512 | Compute |
| BF16 | FP32 | FP32 | SVE2 with SVE BF16, AVX2, AVX-512 | Both |
| BF16 | BF16 | FP32 | SVE2 with SVE BF16, AVX2, AVX-512 | Compute |

The type names correspond to the `ONECOMPBLAS_R_*` enum values: `32F` for
FP32, `64F` for FP64, `8I` for INT8, `32I` for INT32, `16F` for IEEE FP16,
and `16BF` for BF16 stored as `uint16_t` bit patterns.
For INT8, inputs and outputs must not overflow INT32 arithmetic. Unsupported
type combinations return `ONECOMPBLAS_NOT_SUPPORTED`.

`onecompblasGemmBatchedExCompute` accepts the same arguments followed by a
`compute_type`. Setting it to the output type selects the same behavior and
scalar type as `onecompblasGemmBatchedEx`. The additional SVE2, AVX2 and AVX-512 combination
`atype = btype = ctype = ONECOMPBLAS_R_16F` and
`compute_type = ONECOMPBLAS_R_32F` uses FP32 alpha, beta, accumulation and
intermediate C values, then converts the final output to FP16 once after all
K blocks. It retains the existing block-wise FP32 accumulation order, so
rounding can depend on the block size. This combination returns
`ONECOMPBLAS_NOT_SUPPORTED` on generic builds or SVE1.

For example:

```c
_Float16 a[] = {1, 2}, b[] = {3, 4}, c[] = {0};
const void *A[] = {a}, *B[] = {b};
void *C[] = {c};
float alpha = 1, beta = 0;
onecompblasStatus_t status = onecompblasGemmBatchedExCompute(
    ONECOMPBLAS_OP_N, ONECOMPBLAS_OP_N, 1, 1, 2,
    &alpha, A, ONECOMPBLAS_R_16F, 1, B, ONECOMPBLAS_R_16F, 2,
    &beta, C, ONECOMPBLAS_R_16F, 1, 1, ONECOMPBLAS_R_32F);
```

SVE builds additionally support FP16 inputs, output, accumulation, alpha and
beta using `ONECOMPBLAS_R_16F`. Values use IEEE 754 binary16 storage (for
example, `_Float16` on supported AArch64 compilers). Each K block accumulates
using FP16 fused multiply-add, then combines its result with C in FP16; results
can therefore depend on the block size. When compiled with SVE2 enabled,
FP16 inputs with FP32 output, accumulation, alpha and beta are also supported
using `ONECOMPBLAS_R_16F` inputs and `ONECOMPBLAS_R_32F` output. This path
packs adjacent K elements of A and B together, and uses SVE2 `FMLALB`/`FMLALT`
to accumulate each pair into FP32. The intrinsic kernel is used by default.
`-DONECOMPBLAS_SVE2_INLINE_ASM=ON` selects an experimental 4x5 SVE
inline-assembly kernel for even-length K blocks; odd-length blocks continue to
use the intrinsic kernel. This option requires an SVE2 target and may be slower
on some CPUs. SVE1 builds return `ONECOMPBLAS_NOT_SUPPORTED` for FP16-to-FP32.
AVX2 and AVX-512 support FP16 input with FP32 accumulation and either FP32 or FP16
output, but not FP16 accumulation. It expands FP16 during packing and reuses
the FP32 GEMM kernel. Generic builds do not support FP16.

SVE2 builds with the SVE BF16 extension also support BF16 input using
`ONECOMPBLAS_R_16BF`. Matrices store IEEE bfloat16 bit patterns in `uint16_t`;
the library does not use a compiler-specific BF16 public type. Enable it with,
for example, `-DONECOMPBLAS_ARCH=sve
-DONECOMPBLAS_SVE_ARCH=armv8.5-a+sve2+bf16`. Compiler and CPU support for SVE
BF16 is required. Explicit kernel modes do not perform runtime feature checks.

AVX2 and AVX-512 also support BF16 inputs by expanding them to FP32 during packing
and reusing the FP32 GEMM kernel; AVX-512 BF16 instructions are not required.
BF16 input and FP32 output use FP32 alpha, beta, and accumulation with either
API. `onecompblasGemmBatchedExCompute` additionally supports BF16 output with
FP32 alpha, beta, and accumulation (`compute_type = ONECOMPBLAS_R_32F`).
The FP32 output tile is converted to BF16 once after all K blocks, with
round-to-nearest, ties-to-even; NaNs are quieted. BF16 accumulation is not
supported, including through `onecompblasGemmBatchedEx` with BF16 output:
these combinations return `ONECOMPBLAS_NOT_SUPPORTED`. As with other paths,
the K-block size affects the accumulation order.

For BF16 inputs and FP32 accumulation, `-DONECOMPBLAS_BF16_KERNEL=bfdot`
(default) selects SVE `BFDOT`; `-DONECOMPBLAS_BF16_KERNEL=bfmlal` selects
`BFMLALB`/`BFMLALT`. Both pack adjacent K elements as a pair, and an odd K
tail uses only `BFMLALB`, avoiding a padded zero multiplication.
`-DONECOMPBLAS_BF16_KERNEL=bfmmla` selects SVE `BFMMLA` in the same common
kernel. It packs A and B in 2x4 and 4x2 groups, respectively, and rearranges
each C block into 2x2 groups before the kernel and back afterwards. Incomplete
groups are zero-padded. The BFMMLA option requires the SVE2+BF16 target and
`ONECOMPBLAS_BF16_INLINE_ASM=ON`; no runtime feature check is performed.
On Linux, `-DONECOMPBLAS_BF16_KERNEL=auto` includes SVE BFDOT, BFMLAL and
BFMMLA and selects them for each BF16 GEMM: BFMLAL is used when K is less
than 4; otherwise BFMMLA is used when the smallest row and column job
partitions are both at least 32, and BFDOT is used for the remaining shapes. This is a
heuristic, not a guarantee of optimal performance. Auto uses the calling CPU's
L2 cache size from Linux sysfs and matrix dimensions to select blocks, ignoring
the configured `ONECOMPBLAS_BLOCK_*` values for BF16 GEMM. Currently the
resulting M, N and K blocks are bounded by 128, 256 and 512 respectively.
For unknown or inaccessible cache information it reports a warning and uses
the configured blocks. The cache information is cached per calling thread and
CPU; pin callers and workers to comparable cores for predictable tuning on
heterogeneous systems such as DGX Spark. Other datatypes and quantized linear
keep their existing kernels and block sizes.

Auto checks Linux's SVE, SVE2 and SVE-BF16 hardware capability bits before
executing a BF16 GEMM, returning `ONECOMPBLAS_NOT_SUPPORTED` when unavailable.
The SVE build as a whole is compiled for the configured SVE target, however,
so it must only be loaded and run on CPUs supporting that target; this check
does not make the binary safe on arbitrary CPUs. Auto can change instruction
rounding and K-block accumulation order between shapes or CPUs.
Setting `-DONECOMPBLAS_BFMMLA_REUSE_C=ON` additionally retains packed C
across K blocks. This experimental option is off by default; it increases
workspace and can improve or reduce performance depending on matrix and
block sizes.

The three instruction choices need not produce identical results: without
enhanced BF16 enabled through FPCR.EBF, BFDOT and BFMMLA have round-to-odd,
subnormal-flushing, and NaN behavior defined by the architecture rather than
ordinary sequential FP32 fused multiply-add semantics. Applications requiring
specific exceptional-value or rounding behavior must account for the selected
instruction and floating-point environment. BF16 combinations return
`ONECOMPBLAS_NOT_SUPPORTED` on generic builds and SVE builds without SVE2
and SVE BF16.

SVE BF16 builds use the common 4x5 inline-assembly kernel by default. For
`bfdot` or `bfmlal`, set `-DONECOMPBLAS_BF16_INLINE_ASM=OFF` to use the
intrinsic kernel instead; BFMMLA requires the common kernel. Performance can
vary between instruction choices, matrix sizes and processors.

## Packed DBF and GPTQ4 inference

`onecompblasQuantizedLinear` accepts contiguous row-major input `[tokens, K]`
and produces `[tokens, out_features]`. It keeps weights compressed and
dequantizes one tile at a time, using FP32 accumulation. The supported formats are:

- `ONECOMPBLAS_WEIGHT_SIGN1`: `uint8 [out_features, K/8]`, MSB first,
  zero = -1 and one = +1.
- `ONECOMPBLAS_WEIGHT_GPTQ4`: native `int32 [K/8, out_features]`, low
  nibble first, with float32 scales and **already restored** uint8 zero
  points `[ceil(K/group_size), out_features]`. Dequantization is
  `scale * (q - zero)`; groups are contiguous along K.

`onecompblasQuantizedLinearBias` additionally accepts an optional FP32 bias of
length `out_features`, added to the accumulator before output conversion.
`onecompblasQuantizedLinear` remains available without bias.

K must be a positive multiple of eight. Each call uses bounded per-worker
workspace; no buffers may overlap. With SVE, FP16 requires SVE2
and BF16 requires SVE2 plus SVE BF16. AVX2 and AVX-512 also support FP16 and
BF16 activations and outputs for both formats: they unpack weights directly
into packed FP32 A tiles and convert activations to packed FP32 B tiles, reusing
the x86 FP32 kernel. GPTQ4 weights round to the activation type before FP32
accumulation. FP32 is supported on all backends as an unoptimized reference path.
On CPUs with AVX-512 BF16, `-DONECOMPBLAS_AVX512_BF16=ON` enables native
`VDPBF16PS` with FP32 accumulation for both packed quantized formats with
BF16 activations. This option is off by default and does not affect dense GEMM
or FP16. Do not run builds with this option enabled on CPUs without AVX-512 BF16.
There is no runtime CPU feature detection. SVE2 builds vectorize SIGN1 unpacking for aligned
8-element K blocks and use a scalar fallback otherwise. BF16 uses the common inline-assembly kernel when `ONECOMPBLAS_BF16_INLINE_ASM`
is enabled. The `bfmmla` choice applies to dense GEMM only; quantized linear
continues to use `bfdot` in that configuration. The corresponding numerical
differences described above apply here as well.

For the C function, `m` is `out_features`, `k` is K, and `tokens` is the
number of input rows. `m` must be positive and `tokens` nonnegative. `type`
specifies both the input and output dtype. `weight_bytes` must be at least
`m * (k / 8)` for SIGN1 or `m * (k / 8) * sizeof(int32_t)` for GPTQ4.
For GPTQ4, `group_size` must be positive; `scales` and `zeros` must each have
at least `ceil(k / group_size) * m` elements, and `parameter_count` must be
at least that element count. For SIGN1, these three arguments and
`parameter_count` are unused.

For nonzero `tokens`, `weight`, `x`, and `y` are required. If `tokens` is
zero, they may be null, but the format, type, dimensions, weight byte count,
and GPTQ4 parameter requirements are still checked.

Work is divided into output tiles and scheduled dynamically across up to the
OpenMP maximum number of threads. Calls inside an existing OpenMP parallel
region run serially to avoid nested parallelism. For full-core measurements,
set `OMP_NUM_THREADS` to the number of allocated physical cores and use
`OMP_DYNAMIC=FALSE OMP_PROC_BIND=close OMP_PLACES=cores`; small matrices may
not have enough independent output tiles to occupy every thread.

### PyTorch

Build the optional custom operator against the same PyTorch installation that
will load it (the paths below are examples):

```sh
cmake -S onecompBLAS -B build-onecompblas \
  -DONECOMPBLAS_ARCH=sve -DONECOMPBLAS_SVE_ARCH=armv8.5-a+sve2+bf16 \
  -DONECOMPBLAS_TORCH_EXTENSION=ON -DBUILD_SHARED_LIBS=ON \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH="$(python -c 'import torch; print(torch.utils.cmake_prefix_path)')"
cmake --build build-onecompblas
ctest --test-dir build-onecompblas --output-on-failure
```

Convert existing CPU layers explicitly:

```python
from onecomp.cpu.onecompblas import (
    load_library, convert_model, OneCompBLASDBFLinear, OneCompBLASGPTQLinear,
)

load_library("build-onecompblas/onecompblas_torch.so")
dbf_cpu = OneCompBLASDBFLinear(existing_dbf_layer.cpu())
gptq_cpu = OneCompBLASGPTQLinear(existing_gptq_layer.cpu())
# Alternatively, replace all supported layers in a loaded CPU model:
convert_model(model)
```

The wrappers take frozen copies; later changes to the original layer do not
affect them. They are inference-only, require CPU input and preserve its
FP32/FP16/BF16 dtype. DBF input dimensions must be multiples of eight;
after the first product and intermediate scaling, DBF intermediate values
are zero-padded to a multiple of eight for the second product. GPTQ
requires packed 4-bit weights, input and output dimensions
divisible by eight, and standard contiguous group indices (no actorder).
GPTQ v1 and v2 zero-point encodings are normalized during conversion; the
stored scale/zero tensors are copied, not recomputed. Model dtype conversions
also cast the stored floating-point scales and may lose precision; GPTQ scales
are converted to FP32 for the operator during inference. Unsupported configurations
raise an error rather than silently switching execution paths. Model conversion
rejects quantized layers with forward, backward, state-dict save, or state-dict
load hooks instead of silently discarding them.

For GPTQ, bias is cast to the input dtype and added to the FP32 accumulator
before the result is converted to the input dtype.

The original OneComp layers and checkpoint format are unchanged. Test the
optional operator using:

```sh
ONECOMPBLAS_TORCH_LIBRARY="$PWD/build-onecompblas/onecompblas_torch.so" \
  pytest -q tests/onecomp/cpu/test_onecompblas.py
```

This is an initial implementation: low-bit packing and loop scheduling have not
yet been tuned for every matrix size. Measure both decode and prefill on the
target system. The ssblasEx parallel launcher has not been imported.

## Origin and licenses

The ACopy, BCopy, CScale, GemmCore and asm sources were adapted from the local
ssblasEx working tree based on commit
`d8e39ddce6c8a401152b8949e4b33e1323d8ac58`.
Original file-level copyright and license notices are retained.
See `LICENSE` and `THIRD_PARTY_NOTICES`; include both with binary distributions.
