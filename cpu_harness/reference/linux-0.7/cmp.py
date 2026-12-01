import sys, numpy as np

ref = sys.argv[1]
L = np.load(sys.argv[2])
M = np.load(ref + "/eb25_cpu.npz")
G = np.load(ref + "/eb25_gpu.npz")


def rel(a, b, key):
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    if key == "jac":  # relative to each column's largest entry, as in the README
        d = np.abs(a - b) / np.abs(b).max(axis=0, keepdims=True)
    else:
        with np.errstate(divide="ignore", invalid="ignore"):
            d = np.abs(a - b) / np.abs(b)
        d = d[np.isfinite(d)]
    return d


for name, X, Y in (
    ("linux vs mac", L, M),
    ("linux vs gpu", L, G),
    ("mac vs gpu", M, G),
):
    for k in ("hist", "pk", "jac"):
        d = rel(X[k], Y[k], k)
        print(
            f"{name:13s} {k:4s} shape {X[k].shape} max {d.max():.3e} median {np.median(d):.3e} exact-equal {np.mean(X[k] == Y[k]):.3f}"
        )
    h = np.abs(X["hist"] - Y["hist"]) / np.abs(Y["hist"])
    print(
        f"{name:13s} hist max per a-axis candidates:",
        [
            f"{np.nanmax(np.moveaxis(h, ax, 0).reshape(h.shape[ax], -1), axis=1).max():.1e}"
            for ax in range(h.ndim)
        ],
        "per last axis:",
        np.array2string(np.nanmax(h.reshape(-1, h.shape[-1]), axis=0), precision=1),
    )
