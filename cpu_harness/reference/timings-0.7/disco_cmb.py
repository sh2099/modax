"""DISCO-CMB 0.2 unlensed spectra for a batch of the test cosmologies, through the launcher.

    disco --modax 0.7 disco_cmb.py TESTS_DIR TAG n [lensed]

Default grid from the reference cosmology. One call on a batch of other
cosmologies, then three timed calls on the batch. Saves out/dcl_<TAG>_n<n>.npz
(dimensionless C_l) and appends to out/disco_cmb.json.
"""

import os
import resource
import sys
import time

import numpy as np

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, sys.argv[1])
import common  # noqa: E402
import helpers  # noqa: E402
import jax  # noqa: E402

jax.config.update("jax_enable_x64", True)
from discocmb import Grid, lensed_spectra, solve_cmb  # noqa: E402
from discoeb import LCDM  # noqa: E402

tag, n = sys.argv[2], int(sys.argv[3])
lensed = len(sys.argv) > 4


def batch(params):
    return helpers.cosmologies_of(LCDM, params)


t = time.perf_counter()
grid = Grid.from_fiducial(batch(common.perturbed(1))[0])
t_grid = time.perf_counter() - t


def spectra(cosmologies):
    _, cl, _ = solve_cmb(cosmologies, grid=grid)
    out = {name: np.asarray(getattr(cl, name)) for name in ("tt", "te", "ee", "pp")}
    if lensed:
        lens = lensed_spectra(cl, grid)
        out |= {
            "l" + name: np.asarray(getattr(lens, name)) for name in ("tt", "te", "ee")
        }
    return out


cos = batch(common.perturbed(n))
other = batch(common.perturbed(n + 1)[1:] if n > 1 else common.perturbed(2)[1:])
t = time.perf_counter()
spectra(other)
first = time.perf_counter() - t  # noqa: E702
times = []
for _ in range(3):
    t = time.perf_counter()
    out = spectra(cos)
    times.append(time.perf_counter() - t)  # noqa: E702
np.savez(os.path.join(common.OUT, f"dcl_{tag}_n{n}.npz"), **out)
peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
common.record("disco_cmb", f"{tag}_n{n}" + ("_lensed" if lensed else ""),
              {"grid_s": t_grid, "first_call_s": first, "timed_s": times,
               "peak_rss_gib": peak / (2**30 if sys.platform == "darwin" else 2**20),
               "threads": os.environ.get("NUMBA_NUM_THREADS", "14")})  # fmt: skip
