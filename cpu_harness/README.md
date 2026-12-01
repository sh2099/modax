# modax 0.7.0 on the CPU

What the CPU target of branch `cpu-target-0.7` is, what was measured on it,
and how it differs from a GPU. `QUICKSTART.md` beside this file sets it up.

## What changed from upstream 0.7.0

- `modax/_target.py` (new) chooses the target at import and supplies the
  names the kernels are written in: on CUDA numba-cuda-mlir's own, on the
  CPU plain-numba stand-ins. Every other module imports them from there.
- `modax/_enzyme_cpu.py` (new) builds Enzyme's forward sweeps for the CPU
  and links them into the kernels. The CPU target has no other derivatives.
- `modax/_vendor/ast_transforms/` (new) is numba-cuda-mlir 0.5.1's
  `ast_transforms` package (NVIDIA, Apache-2.0, `LICENSE` beside it), with
  its import paths changed and nothing else. modax 0.7 writes loops over
  `consteval`, which numba-cuda-mlir unrolls before typing; plain numba has
  no such pass, so the CPU target runs this copy. It is applied when
  `cuda.jit` is given `experimental_ast_transforms=True` or, left unsaid,
  when the function can see `consteval`, which is numba-cuda-mlir's rule.
  Whether to carry NVIDIA's code this way is an open question for upstream.
- The kernel builders (`_generated.py`, `_blocks.py`) write the CPU kernel
  as a parallel loop over trajectories for each block. On the device every
  block shares one launch and a reader waits for the nodes its upstream
  publishes. Here the blocks run one after another in dependency order, so
  a wait returns at once.
- The launch (`_jax_numba_custom_call.py`) calls the CPU kernel through
  `jax.pure_callback`.
- `modax/_precision.py` installs single precision in plain numba on the CPU
  (`install_single_typing` in `_target.py`).
- `pyproject.toml`: the two CUDA packages are not dependencies on macOS.
- Tests take `cuda` from `modax._target`; four modules that test the CUDA
  compile path alone skip on the CPU.

`MODAX_TARGET=cpu` forces the CPU target where the CUDA stack is installed.
`MODAX_SERIAL=1` makes the kernel's loops serial, for debugging.

## Results on an M4 Pro (14 cores), 2026-11-30

| Suite, unedited | Result | Time |
|---|---|---|
| modax 0.7.0 | 204 passed, 6 skipped, 1 failed | 7 min 40 s |
| DISCO-EB 2.5.0 | 132 passed, 1 skipped (14 slow tests deselected) | 4 min 15 s |
| DISCO-CMB 0.2.1 | 13 passed | 4 min 38 s, 6.3 GB peak |

modax's skips are the four CUDA-only modules, the one test that reads the
GPU's cache size and SM count, and `test_gradsolve_reference.py` (gradsolve
not installed). `test_precision.py`, single precision in a process of its
own, passes.

First calls in a process (nothing compiled is cached on disk): P(k) 31 s,
its five-parameter derivative 84 s, the DISCO-CMB grid 47 to 56 s and the
first spectra after it 4 to 7 s.

## Timings: against the earlier stacks and CLASS (2026-12-01)

One pass on the M4 Pro, one job at a time, with about one core of other
work running throughout. DISCO-EB's test batch: `_perturbed_cosmologies(n)`
at the 128 wave modes of `MATTER_POWER_K`, P(k) as its tests compute it.
Warm times: the median of three calls after a call on a different batch.
Scripts, the log and every number: `reference/timings-0.7/`.

| Warm, 14 threads | 2.5.0 on modax 0.7 | 2.1.0 on 0.5 | 2.0.1 on 0.3 |
|---|---|---|---|
| P(k), 1 cosmology | 0.014 s | 0.015 s | 0.014 s |
| P(k), 128 cosmologies | 0.62 s | 0.97 s | 1.00 s |
| P(k), 1024 cosmologies | 4.9 s | 8.0 s | 8.1 s |
| P(k), 128, one thread | 6.3 s | 9.7 s | 10.0 s |
| P(k), 128, rtol = atol = 1e-5 | 0.88 s | 1.40 s | 1.41 s |
| Derivative of summed P(k), 5 parameters | 0.070 s | 0.088 s | 0.24 s |
| First P(k) call in a process | 31 s | 17.5 s | 20 s |
| CMB TT/TE/EE, 4 cosmologies | 0.11 s | | 0.13 s |
| CMB TT/TE/EE, 128 cosmologies | 2.3 s (lensed 4.1 s) | | 7.8 s |

The CMB columns are DISCO-CMB 0.2.1 and 0.1.0, each on its default grid;
0.2.1's reaches l = 3400 and 0.1.0's was accurate to l = 1200. The 2.0.1
derivative is `jax.value_and_grad`; the others are `jax.jacfwd`.

So for batches the new stack is 1.6 times faster than either earlier one on
the same machine, and compiles for half as long again. P(k) from one thread
and from fourteen is bitwise equal.

### CLASS on the same Mac

classy 3.4.2, the same 128 cosmologies and wave modes, in the three
configurations of the 2026-11-19 comparison: C1, the settings of DISCO-EB's
own test (CLASS defaults); C2, CLASS on DISCO-EB's equations (RECFAST, no
reionization, l_max 15 for photons and neutrinos, no neutrino fluid
approximation); C5, equal accuracy (C2's thermal history and photon l_max
with CLASS's own neutrino treatment). The reference R is C2 with
everything converged (neutrino l_max 80, photon 30, dense k, tolerance
1e-6). D5 is DISCO-EB with `DISCO_LMAX_NR=50` at rtol = atol = 1e-5.

| 128 cosmologies | 14 threads | 14 processes | 1 thread | Largest error vs R |
|---|---|---|---|---|
| C1: CLASS, test settings | 4.5 s | 2.7 s | 26 s | 6.9e-4 |
| C2: CLASS, matched | 5.3 s | 3.6 s | 36 s | 3.8e-3 |
| C5: CLASS, equal accuracy | 4.9 s | 3.4 s | 33 s | 2.0e-4 |
| D1: DISCO-EB 2.5 default | 0.62 s | | 6.3 s | 3.8e-3 |
| D5: DISCO-EB 2.5, equal accuracy | 1.37 s | | 13.6 s | 2.6e-4 |
| D5 on DISCO-EB 2.0.1 (today) | 2.03 s | | | 2.0e-4 |

| DISCO-EB 2.5 against CLASS at its best (14 processes) | Ratio | 2.0.1, 2026-11-19 |
|---|---|---|
| Same equations, 128 cosmologies (C2 / D1) | 5.9 | 3.5 |
| Same equations, 1024 (28.1 s / 4.9 s) | 5.7 | 3.4 |
| Same equations, one thread each | 5.8 | 3.4 |
| Equal accuracy, 128 (C5 / D5) | 2.5 | 1.6 |
| Equal accuracy, 1024 (29.1 s / 11.1 s) | 2.6 | 1.5 |
| Derivative in 5 parameters (CLASS: 11 runs as 11 processes, 0.35 s) | 5.0 | 1.3 |
| CMB TT/TE/EE, 128 cosmologies (14.6 s / 2.3 s) | 6.3 | 2.8 |

- "Equal accuracy" is not quite equal now: D5 is 2.6e-4 from R where C5 is
  2.0e-4, and D5 on 2.0.1 was 2.0e-4.
- At its default tolerance 2.5 is further from CLASS on its own equations
  (C3, C2 with dense k) than 2.0.1 was: 6.2e-4 against 3.4e-4. At 1e-5 it is
  1.8e-4 against 4.8e-5, and at 1e-6, 7.7e-5. 2.5 solves in single
  precision; whether that is the cause was not tested.
- The high-k offset from CLASS's defaults is unchanged: -0.21 percent above
  k = 0.2 / Mpc, the neutrino truncation at l = 15.
- The CMB comparison is no longer limited to l = 1200. Against CLASS at
  DISCO-CMB's test settings, over 128 cosmologies and l = 2 to 2500: TT
  within 0.18 percent, EE 0.40 percent, TE 0.25 percent of sqrt(TT EE).
  DISCO-CMB 0.1.0 was 3.2 percent off in TT above l = 1500.
- CLASS's CMB time is for unlensed spectra to l = 2500; DISCO-CMB's grid
  goes to 3400.

Not rerun for 2.5: the split of a call into its stages, the `solve_eb`
Jacobian, and anything on a GPU beyond the comparison below.

## The one failing modax test

`test_blocks.py::test_the_reader_reads_the_upstream_between_its_steps`
asks the upstream `b' = -a b`, solved at `rtol = 1e-8`, to be within about
1.1e-7 of `exp(-a t)`; the CPU's error is 1.16e-7. It is not the blocks: a
plain `modax.solve` of the same equation gives the same numbers
(`reference/gpu-check-0.7/plain.py`):

| | Tsit5 | Rodas5P |
|---|---|---|
| CPU against GPU | equal to 1e-16 | differ by about 1e-7 |
| error against `exp(-a t)` | 3e-10 on both | up to 1.3e-7 (CPU), 9.2e-8 (GPU) |
| rejected steps, three trajectories | 0 on both | 0, 6, 18 (CPU); 0, 9, 11 (GPU) |

Rodas5P rejects steps on a scalar linear decay on both devices and takes a
different step sequence on each. The likely reading, not confirmed, is that
its error estimate is at rounding level on this problem, so last-digit
differences decide which steps are rejected. The GPU passes the test with a
third of the allowance to spare. The test is left as upstream wrote it.

## Against a GPU

calx069, RTX A400 (4 GB), upstream modax 0.7.0 and DISCO-EB 2.5.0 with
DISCO-EB's locked CUDA 13 stack. Scripts and arrays are in
`reference/gpu-check-0.7/`.

| Same inputs, CPU against GPU | Largest difference | Median |
|---|---|---|
| `delta_c`, `delta_b`, `R`, 32 modes, a = 1e-5 to 1 | 1e-4 for a >= 1e-3, 1.8e-3 before | 1e-6 |
| P(k), 32 modes | 2.1e-4 | 1e-6 |
| `jacfwd` of P(k) in `omega_c`, `omega_b`, of the column's largest | 7.5e-5 | 1e-6 |
| `C_l` TT, l = 2 to 90 | 7.2e-5 | 2.7e-5 |
| `C_l` EE, l = 2 to 90 | 2.3e-4 | 3.5e-5 |
| `C_l` lensing potential, l = 2 to 90 | 1.7e-6 | 7e-7 |

DISCO-EB's tolerance is 1e-4. The `C_l` are on a grid of multipoles to 100:
the 4 GB card cannot hold DISCO-CMB's default tables, and 6 of DISCO-CMB's
13 tests run out of memory on it.

The GPU path of this branch: modax's suite on calx069 from upstream's source
and from this branch's gives 235 passed, 8 failed, 3 skipped both times,
the same tests (the 8 need matplotlib, which was not installed). Outputs
and generated kernel source were not compared bit for bit.

On the same GPU, DISCO-EB 2.5.0's own suite gives 131 passed, 1 failed:
`test_recfast_matches_class[N128]`, the baryon sound speed 1.03 percent from
CLASS against a gate of 1 percent, with classy 3.4.3. The CPU passes it with
classy 3.3.4 and 3.4.2. Not looked into.

## On Linux

cap006a, 2 x Xeon E5-2690 v4 (28 cores), RHEL 9 with an Ubuntu 24.04
userland, 28 threads, no GPU used; this branch cloned from GitHub at
`7e97f1d`, 2026-12-01. `reference/linux-0.7/` has the build script and the
comparison.

| | Linux | Mac |
|---|---|---|
| modax suite | 204 passed, 6 skipped, 1 failed, 21 min 30 s | the same, 7 min 40 s |
| DISCO-EB 2.5.0 suite | 132 passed, 1 skipped, 11 min 46 s | the same, 4 min 15 s |
| DISCO-CMB 0.2.1 suite | 13 passed, 11 min 19 s, 14.2 GB peak | 13 passed, 4 min 38 s, 6.3 GB |
| P(k), 32 modes: first call / warm | 88 s / 0.036 s | 31 s / 0.013 s |
| `jacfwd`, 2 parameters: first / warm | 116 s / 0.089 s | 45 s / 0.026 s |
| CMB grid / first spectra / new cosmology | 119 s / 12.4 s / 0.27 s | 52 s / 5 s / 0.07 s |
| lensed TT at l = 220 | 6385.979 muK^2 | 6385.931 |

The failing modax test fails by the same amount (1.156e-7). Linux against
the Mac on `eb_dump.py`: histories to 9.9e-5 at most (3.5e-6 for a >= 0.01),
P(k) to 3.5e-6, its jacobian to 2.1e-5; not bit for bit. Linux against the
GPU reproduces the Mac's figures above (P(k) 2.1e-4, jacobian 7.0e-5). Why
DISCO-CMB's suite takes twice the Mac's memory was not looked into; the CMB
example alone peaks at 6.9 GB.

## Single precision: where the CPU is not the GPU

DISCO-EB 2.5 always solves in single precision. On the CPU:

- **States, steps, error control: float32,** by the same changes to numba's
  typing that the device target makes to numba-cuda-mlir's.
- **Enzyme's sweeps: double.** The float32 arguments are widened, the
  derivative taken in double and the result rounded. In float32 on the CPU
  the explicit time derivative of DISCO-EB's baryon sound speed is NaN for
  a below about 3e-7 (an intermediate overflows). The NaN enters the node
  table the perturbations read, and they accept no step. On the GPU the
  same float32 derivative is finite but rounding noise: -2.3e-7 at
  a = 2e-7, where double gives 1.4e-17 (`reference/gpu-check-0.7/cs2_gpu.py`).
  Why the device does not overflow is not known; its optimisation passes
  run before Enzyme on the CPU (`MODAX_ENZYME_PREPASSES`) did not remove
  the NaN.
- **Integer-only operations stay double** (`i / n`, `math.sqrt(i)`): numba's
  lowering returns a double for them whatever their typing says.
- **Division is IEEE's.** The device's link options (approximate division,
  denormals flushed to zero) have no counterpart.

Not checked: that the compiled single-precision kernel holds no other
double arithmetic.

## Not done on this branch

- CPU tests of its own (the 0.5 branch's `test_cpu_target.py` and
  `test_enzyme_cpu.py` are not adapted yet), so `test_enzyme_jacobian.py`
  has no CPU counterpart here.
- A bit-for-bit comparison of the CUDA path with upstream.
- Runs with `MODAX_SERIAL=1 NUMBA_BOUNDSCHECK=1`.
