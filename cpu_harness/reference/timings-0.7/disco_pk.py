"""DISCO-EB 2.5 P(k) timings and values for the test batch, through the launcher.

    [DISCO_LMAX_NR=50] [NUMBA_NUM_THREADS=1] disco --modax 0.7 disco_pk.py TESTS_DIR TAG n [tol ...]

P(k) as DISCO-EB's tests compute it (tests/helpers.py::_matter_power:
solve_eb keeping delta_c and delta_b today, thermo_weight 0.1). For each
tolerance: one call on a batch of other cosmologies, then three timed calls on
the batch. Saves out/disco_<TAG>_tol<tol>_n<n>.npy and appends to out/disco_pk.json.
"""

import os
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
from discoeb import LCDM  # noqa: E402

tag, n = sys.argv[2], int(sys.argv[3])
tols = [float(t) for t in sys.argv[4:]] or [1e-4]
K = helpers.MATTER_POWER_K
assert np.array_equal(K, common.MATTER_POWER_K)
assert helpers._perturbed_cosmologies(128) == common.perturbed(128)
env = {
    k: v
    for k, v in os.environ.items()
    if k.startswith("DISCO_L") or k in ("DISCO_RSA", "NUMBA_NUM_THREADS")
}


def batch(params):
    return helpers.cosmologies_of(LCDM, params)


def pk(cosmologies, tol):
    return np.asarray(
        jax.block_until_ready(helpers._matter_power(K, cosmologies, rtol=tol, atol=tol))
    )


t = time.perf_counter()
pk(batch(common.perturbed(1)), 1e-4)
first = time.perf_counter() - t
for tol in tols:
    cos = batch(common.perturbed(n))
    other = batch(common.perturbed(n + 1)[1:] if n > 1 else common.perturbed(2)[1:])
    t = time.perf_counter()
    pk(other, tol)
    warmup = time.perf_counter() - t  # noqa: E702
    times = []
    for _ in range(3):
        t = time.perf_counter()
        p = pk(cos, tol)
        times.append(time.perf_counter() - t)  # noqa: E702
    np.save(os.path.join(common.OUT, f"disco_{tag}_tol{tol:g}_n{n}.npy"), p)
    common.record("disco_pk", f"{tag}_tol{tol:g}_n{n}",
                  {"env": env, "first_call_in_process_s": first, "warmup_batch_s": warmup, "timed_s": times,
                   "finite": bool(np.isfinite(p).all())})  # fmt: skip
