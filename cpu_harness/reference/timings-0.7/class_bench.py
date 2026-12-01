"""CLASS timings for a batch of cosmologies at a named configuration.

    OMP_NUM_THREADS=<t> python -B class_bench.py serial pk|cl CONFIG [n]
    python -B class_bench.py pool pk|cl CONFIG [n] [procs]

serial: one cosmology after another, CLASS on OMP_NUM_THREADS threads.
pool: `procs` processes of one thread each, started and warmed before the clock.
Saves out/class_<what>_<CONFIG>_n<n>.npy (or .npz) and appends to out/class_bench.json.
"""

import multiprocessing as mp
import os
import sys
import time

import numpy as np

sys.dont_write_bytecode = True
import common  # noqa: E402


def _one(args):
    what, param, name = args
    if what == "pk":
        return common.class_pk(param, common.PK_CONFIGS[name])
    return common.class_cl(param)


if __name__ == "__main__":
    mode, what, name = sys.argv[1:4]
    n = int(sys.argv[4]) if len(sys.argv) > 4 else 128
    cos = common.perturbed(n)
    jobs = [(what, c, name) for c in cos]
    if mode == "serial":
        _one(jobs[0])
        t0 = time.perf_counter()
        res = [_one(j) for j in jobs]
        wall = time.perf_counter() - t0
        key = (
            f"{what}_{name}_n{n}_threads{os.environ.get('OMP_NUM_THREADS', 'default')}"
        )
    else:
        procs = int(sys.argv[5]) if len(sys.argv) > 5 else 14
        os.environ["OMP_NUM_THREADS"] = "1"
        with mp.get_context("spawn").Pool(procs) as pool:
            pool.map(
                _one,
                [(what, c, name) for c in common.perturbed(procs + 1)[1:]],
                chunksize=1,
            )
            t0 = time.perf_counter()
            res = pool.map(_one, jobs, chunksize=1)
            wall = time.perf_counter() - t0
        key = f"{what}_{name}_n{n}_procs{procs}"
    stem = os.path.join(common.OUT, f"class_{what}_{name}_n{n}")
    if what == "pk":
        np.save(stem + ".npy", np.stack([r[0] for r in res]))
    else:
        np.savez(
            stem + ".npz",
            **{k: np.stack([r[0][k] for r in res]) for k in ("tt", "te", "ee")},
        )
    common.record(
        "class_bench",
        key,
        {
            "wall_s": wall,
            "per_cosmology_median_s": float(np.median([r[1] for r in res])),
        },
    )
