# Quick start: DISCO-EB 2.5 and DISCO-CMB 0.2 on the CPU

modax 0.7.0 with a CPU target (branch `cpu-target-0.7` of this fork) runs
DISCO-EB v2.5.0 and DISCO-CMB v0.2.1 without a GPU. Neither is edited.

For an Apple Silicon Mac. Needs `git`, `uv`, `cmake` and the Xcode
command-line tools; about 1 GB of disk once built (4.5 GB during the build)
and about ten minutes. Linux is at the end.

## Set up

Everything goes side by side in one directory, which is where the launcher
looks by default.

```bash
mkdir disco-cpu && cd disco-cpu

git clone -b cpu-target-0.7 https://github.com/sh2099/modax.git modax-0.7
git clone -b v2.5.0 https://github.com/cosmo-sims/DISCO-EB.git DISCO-EB-2.5
git clone -b v0.2.1 https://github.com/cosmo-sims/DISCO-CMB.git DISCO-CMB-0.2

# LLVM 15 tools, the Enzyme plugin and a Python environment, into ./enzyme-toolchain
modax-0.7/cpu_harness/build_enzyme_toolchain.sh
```

## Run

```bash
export PYTHONDONTWRITEBYTECODE=1     # keeps the checkouts clean

modax-0.7/cpu_harness/disco --modax 0.7 modax-0.7/cpu_harness/examples/pk_2.5.py
modax-0.7/cpu_harness/disco --modax 0.7 modax-0.7/cpu_harness/examples/cmb_0.2.py
```

`disco` takes what `python` takes: a script, `-m module` or `-c code`. Your
own scripts need no change: the launcher supplies the `numba_cuda_mlir` name
DISCO-EB imports before the script starts. Its first line says what ran,
e.g. `disco: modax 0.7.0 (..., cpu, enzyme derivatives, numba 0.61.2),
discoeb source (0c10197), discocmb source (b04fcfa)`.

On an M4 Pro (14 cores):

- `pk_2.5.py`: P(k) at 32 modes takes 31 s on the first call, which compiles
  the kernel, and 0.013 s after; its derivative in two parameters 45 s and
  0.026 s. It prints P = 81116.3 Mpc^3 at the peak.
- `cmb_0.2.py`: 59 s in all, 52 s of it the grid, 5 s the first lensed
  spectra and 0.07 s those of a new cosmology; 6.7 GB of memory at its peak.
  It prints TT = 6385.931 muK^2 at l = 220.

Nothing compiled is kept between processes, so every run pays the first
call again.

The test suites:

```bash
(cd DISCO-EB-2.5  && ../modax-0.7/cpu_harness/disco --modax 0.7 -m pytest tests -p no:cacheprovider --benchmark-disable)
(cd DISCO-CMB-0.2 && ../modax-0.7/cpu_harness/disco --modax 0.7 -m pytest tests -p no:cacheprovider --benchmark-disable)
(cd modax-0.7 && MODAX_ENZYME_TOOLS=$PWD/../enzyme-toolchain ../enzyme-toolchain/venv/bin/python -m pytest tests -p no:cacheprovider)
```

Expected on an M4 Pro: DISCO-EB 132 passed, 1 skipped (4 min; its 14 slow
tests are deselected); DISCO-CMB 13 passed (5 min, 6 GB); modax 204 passed,
6 skipped, 1 failed (8 min). The failure is
`test_blocks.py::test_the_reader_reads_the_upstream_between_its_steps`, a
tolerance missed by 5 percent; `README.md` says why.

## Know before use

- **Derivative sweeps are in double.** DISCO-EB solves in single precision.
  The states, steps and error control are float32 here as on a GPU, but
  Enzyme's sweeps differentiate in double and round the result. In float32
  on the CPU one of DISCO-EB's derivatives is NaN and no perturbation step
  is accepted. `README.md` has the measurement on both devices.
- **The CPU and a GPU agree to the solver's tolerance, not to the last
  digit:** a median of 1e-6 and at most 2e-4 in P(k) and in the `C_l`.
- **CLASS version.** DISCO-CMB's lensing test needs classy 3.4 (its lock has
  3.4.2, which the toolchain script installs). Against classy 3.3.4 the
  lensing potential at l = 11 is 0.66 percent off and that test fails; the
  two CLASS versions differ by 0.56 percent there.
- **Batched derivatives** with error weights of shape `(N, n_vars)` given to
  a plain `modax.solve` under `jax.vmap(jax.jacfwd(f))` raise on 0.7.0, on a
  GPU too ([lawrenceberry/modax#2](https://github.com/lawrenceberry/modax/issues/2)).
  DISCO-EB 2.5.0's own `vmap(jacfwd(P(k)))` is right.
- **Other layouts:** `MODAX_07`, `DISCO_EB`, `DISCO_CMB`, `ENZYME_TOOLCHAIN`
  and `DISCO_PYTHON` override each location.
- **Earlier stacks:** DISCO-EB 2.1.0 runs on branch `cpu-target-0.5` and
  2.0.1 on `cpu-target-0.3`; each has its own `cpu_harness/QUICKSTART.md`.

## Linux (x86-64)

No toolchain to build: `numba-enzyme-cuda`'s Linux wheel carries the LLVM 15
tools and the Enzyme plugin, and modax finds them there with no
`MODAX_ENZYME_TOOLS`. The wheel needs glibc 2.38 or newer (Ubuntu 24.04; not
RHEL 9). Needs `git`, `uv`, and `g++` and `make` for classy. Clone as above,
then in place of `build_enzyme_toolchain.sh`:

```bash
uv venv --python 3.12 venv
uv pip install --python venv/bin/python --no-config \
    numba==0.61.2 llvmlite==0.44.0 numpy==2.2.6 jax==0.10.2 jaxlib==0.10.2 \
    scipy==1.18.0 networkx==3.6.1 cvxopt==1.3.3 classy==3.4.2.0 \
    pytest==9.1.1 pytest-benchmark==5.2.3 pytest-regressions==2.11.0
uv pip install --python venv/bin/python --no-config --no-deps numba-enzyme-cuda==0.3.1
export DISCO_PYTHON=$PWD/venv/bin/python
```

and run as above. `--no-deps` keeps the CUDA packages out, so modax takes
the CPU target; beside a CUDA stack set `MODAX_TARGET=cpu`.

Run on 2026-12-01 from this branch on GitHub, on a 28-core Xeon E5-2690 v4
(RHEL 9, so inside an Ubuntu 24.04 sandbox; `reference/linux-0.7/` has the
script that built it): the three suites give the Mac's counts, the one
modax failure included with the same number, and the examples the Mac's
values to six digits. It is slower than the M4 Pro: `pk_2.5.py` takes 88 s
on the first call and 0.036 s warm, `cmb_0.2.py` 2 min 16 s; the suites 22,
12 and 11 minutes. DISCO-CMB's suite peaked at 14 GB of memory there.
