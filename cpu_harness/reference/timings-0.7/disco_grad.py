"""DISCO-EB 2.5: derivative of summed P(k) in five density parameters, as its own test takes it.

    [NUMBA_NUM_THREADS=1] disco --modax 0.7 disco_grad.py TESTS_DIR

jax.jacfwd of sum P(k) in (Omega_m, Omega_b, H_0, T_cmb, N_eff) for the reference
cosmology (tests/test_observables.py::test_matter_power_spectrum_derivatives, five columns).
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
import jax.numpy as jnp  # noqa: E402
from discoeb import LCDM  # noqa: E402

K = helpers.MATTER_POWER_K
cosmology = helpers._perturbed_cosmologies(1)[0]
names = helpers.DENSITY_PARAMETERS
theta = jnp.asarray([cosmology[name] for name in names])


def total_power(t):
    params = {**cosmology, **dict(zip(names, t))}
    return jnp.sum(helpers._matter_power(K, helpers.cosmologies_of(LCDM, params)))


value_and_grad = jax.jacfwd(lambda t: (total_power(t),) * 2, has_aux=True)


def timed(f, repeats):
    out = []
    for _ in range(repeats):
        t = time.perf_counter()
        r = jax.block_until_ready(f(theta))
        out.append(time.perf_counter() - t)  # noqa: E702
    return r, out


(grad, value), first = timed(value_and_grad, 1)
(grad, value), warm = timed(value_and_grad, 3)
_, first_value = timed(total_power, 1)
_, value_only = timed(total_power, 3)
common.record("disco_grad", "threads" + os.environ.get("NUMBA_NUM_THREADS", "14"),
              {"first_s": first[0], "warm_s": warm, "value_only_s": value_only, "value": float(value),
               "grad": np.asarray(grad).tolist(), "parameters": list(names)})  # fmt: skip
