"""The cosmologies, wave modes and CLASS settings of the timing comparison.

The 128 cosmologies and 128 wave modes are DISCO-EB's test set
(tests/helpers.py of v2.5.0: _perturbed_cosmologies, MATTER_POWER_K), copied
here so that a CLASS worker needs neither DISCO-EB nor JAX; disco_pk.py
checks the copy against the original. The CLASS configurations are those of
the 2026-11-19 comparison, under the same names.
"""

import os
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")
os.makedirs(OUT, exist_ok=True)

REFERENCE_COSMOLOGY = {
    "Omega_m": (0.02238280 + 0.1201075) / 0.6732117**2,
    "Omega_b": 0.02238280 / 0.6732117**2,
    "w_DE_0": -1.0, "w_DE_a": 0.0, "cs2_DE": 1.0, "Omega_k": 0.0,
    "A_s": 2.100549e-9, "n_s": 0.9660499, "H_0": 67.32117, "T_cmb": 2.7255,
    "Y_He": 0.2454006, "N_eff": 3.046, "N_mnu": 0.0, "m_nu": 0.0, "k_p": 0.05,
}  # fmt: skip
MATTER_POWER_K = np.geomspace(1.0e-4, 1.0, 128, dtype=np.float64)


def perturbed(n):
    if n == 1:
        return [REFERENCE_COSMOLOGY.copy()]
    out = []
    for ph in np.linspace(-1.0, 1.0, n, dtype=np.float64):
        param = REFERENCE_COSMOLOGY.copy()
        omega_b_h2 = 0.02238280 * (1.0 + 0.006 * ph)
        omega_c_h2 = 0.1201075 * (1.0 - 0.008 * ph)
        h = 0.6732117 * (1.0 + 0.004 * np.sin(np.pi * ph))
        param.update(
            {
                "Omega_m": (omega_b_h2 + omega_c_h2) / h**2,
                "Omega_b": omega_b_h2 / h**2,
                "H_0": 100.0 * h,
                "Y_He": REFERENCE_COSMOLOGY["Y_He"]
                * (1.0 + 0.003 * np.cos(0.5 * np.pi * ph)),
                "T_cmb": REFERENCE_COSMOLOGY["T_cmb"] * (1.0 + 0.0015 * ph),
                "N_eff": REFERENCE_COSMOLOGY["N_eff"]
                * (1.0 + 0.002 * np.sin(2.0 * np.pi * ph)),
            }
        )
        out.append(param)
    return out


def class_base(param):
    h = param["H_0"] / 100.0
    return {
        "h": h, "omega_b": param["Omega_b"] * h**2,
        "omega_cdm": (param["Omega_m"] - param["Omega_b"]) * h**2,
        "T_cmb": param["T_cmb"], "YHe": param["Y_He"], "N_ur": param["N_eff"],
        "N_ncdm": 0, "Omega_k": 0.0,
    }  # fmt: skip


def merge(*ds):
    out = {}
    for d in ds:
        out.update(d)
    return out


THERMO = {"recombination": "recfast", "reio_parametrization": "reio_none"}
LMAX15 = {"l_max_g": 15, "l_max_pol_g": 15, "l_max_ur": 15}
NO_UFA = {"ur_fluid_approximation": 3}  # ufa_none
K20 = {"k_per_decade_for_pk": 20, "k_per_decade_for_bao": 140}
M = merge(THERMO, LMAX15, NO_UFA, {"P_k_max_1/Mpc": 2.0})
# the IDs of the run ledger
PK_CONFIGS = {
    "C1": {},  # DISCO-EB's test settings: CLASS defaults (HyRec, reio_camb, UFA, l_max 12/10/17)
    "C2": M,  # matched: DISCO-EB's physics and truncation
    "C3": merge(M, K20),  # matched, dense k
    "C5": merge(THERMO, {"l_max_g": 15, "l_max_pol_g": 15, "P_k_max_1/Mpc": 2.0}),  # equal accuracy
    "R": merge(THERMO, NO_UFA, K20, {"l_max_g": 30, "l_max_pol_g": 30, "l_max_ur": 80,
                                     "P_k_max_1/Mpc": 2.0, "tol_perturbations_integration": 1e-6}),
}  # fmt: skip


def class_pk(param, extra, k_values=MATTER_POWER_K):
    """``(P(k), seconds)`` of one cosmology: DISCO-EB's test dictionary plus ``extra``."""
    from classy import Class

    c = Class()
    c.set(merge(class_base(param), {"A_s": param["A_s"], "n_s": param["n_s"], "k_pivot": 0.05,
                                    "output": "mPk", "P_k_max_1/Mpc": float(k_values[-1]) * 1.1,
                                    "z_max_pk": 0.0}, extra))  # fmt: skip
    try:
        t0 = time.perf_counter()
        c.compute()
        pk = np.array([c.pk_lin(float(k), 0.0) for k in k_values])
        return pk, time.perf_counter() - t0
    finally:
        c.struct_cleanup()
        c.empty()


CL_LMAX = 2500


def class_cl(param, extra=None):
    """Unlensed ``{tt, te, ee}`` (dimensionless C_l, l = 0..CL_LMAX) and seconds: DISCO-CMB's test settings."""
    from classy import Class

    c = Class()
    c.set(merge(class_base(param), {"output": "tCl,pCl", "modes": "s", "lensing": "no",
                                    "l_max_scalars": CL_LMAX, "A_s": param["A_s"], "n_s": param["n_s"],
                                    "k_pivot": param["k_p"]}, THERMO, extra or {}))  # fmt: skip
    try:
        t0 = time.perf_counter()
        c.compute()
        raw = c.raw_cl(CL_LMAX)
        return {
            k: np.asarray(raw[k]) for k in ("tt", "te", "ee")
        }, time.perf_counter() - t0
    finally:
        c.struct_cleanup()
        c.empty()


def record(name, key, entry):
    """Append ``entry`` to the list at ``key`` of ``out/<name>.json`` and print it."""
    import json

    path = os.path.join(OUT, name + ".json")
    meta = json.load(open(path)) if os.path.exists(path) else {}
    entry = {**entry, "load": list(os.getloadavg())}
    meta.setdefault(key, []).append(entry)
    json.dump(meta, open(path, "w"), indent=1)
    print(key, json.dumps(entry), flush=True)
