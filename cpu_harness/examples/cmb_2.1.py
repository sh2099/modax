"""DISCO-CMB on DISCO-EB 2.1.0 on the CPU target: unlensed TT, TE and EE of one cosmology.

cpu_harness/disco --modax 0.5 cpu_harness/examples/cmb_2.1.py

Needs DISCO-CMB at commit 5190ccb, which the launcher finds in
../../DISCO-CMB-eb2.1 or where DISCO_CMB says. No reionization (the
cosmology's default), 128 wave modes, 1000 saves, and multipoles to 1200,
the range DISCO-CMB's tests hold against CLASS.
"""

import time

import jax
import numpy as np
from discocmb import cmb_grids, cmb_k_grid, compute_cl_power_spectrum_batch
from discoeb import LCDM

planck = LCDM.from_density_parameters(
    Omega_m=0.3142, Omega_b=0.0494, H_0=67.32,
    A_s=2.1e-9, n_s=0.966, T_cmb=2.7255, Y_He=0.2454, N_eff=3.046,
)  # fmt: skip
ells = np.array([2, 10, 30, 100, 220, 540, 810, 1200])


def timed(f):
    start = time.perf_counter()
    out = jax.block_until_ready(f())
    return out, time.perf_counter() - start


# The grids and the projection operator come from a fiducial cosmology, once.
grids, setup = timed(
    lambda: cmb_grids(planck, k_values=cmb_k_grid(planck, n=128), ells=ells)
)


def spectra(cosmology):
    return compute_cl_power_spectrum_batch([cosmology], grids=grids)


(_, _, dl), first = timed(lambda: spectra(planck))
# a cosmology not seen before: nothing of it is cached, nothing compiles
_, fresh = timed(lambda: spectra(planck.replace(omega_c=1.01 * planck.omega_c)))

print(
    f"D_l in muK^2; grids {setup:.1f} s, first call {first:.1f} s, a new cosmology {fresh:.2f} s"
)
print("    l          TT          TE          EE")
for i, ell in enumerate(ells):
    print(f"{ell:5d} {dl.tt[0, i]:11.3f} {dl.te[0, i]:11.4f} {dl.ee[0, i]:11.5f}")
