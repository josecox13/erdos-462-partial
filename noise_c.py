"""Scaling of the fluctuations with C, from saved cell sums cells/cells_k.npy
(made by window.py with C=1, SHIFT=14; valid for any C' <= 1).

For each C' prints: min LB, mean (UB+LB)/2 minus the smooth mean M, sd of the
residual and of the zero-sum Z, regression slope of r on Z, and the residual
sd after removing Z, all in units of sqrt(C') x^(-1/4).
usage: python noise_c.py k0 k1
"""
import math, sys
import numpy as np
from window import windows
import mean_exact as me
from resid import Zpred

G = np.load("zeros300.npy")
print(" k   C      minLB/C    bias/(sqrtC x^-1/4)  sd/(..)  sdZ/(..)  slope  sd(r-Z)/(..)")
for k in range(int(sys.argv[1]), int(sys.argv[2])):
    X0, X1 = 2 ** k, 2 ** (k + 1)
    g = 2 ** (int(math.log2(math.sqrt(X0) * math.log(X0) ** 2)) - 14)
    cs = np.load(f"cells/cells_{k}.npy")
    F = np.concatenate(([0.0], np.cumsum(cs)))
    n_starts = (X1 - X0) // g
    for C in (1.0, 0.25, 0.0625):
        LB, UB = windows(X0, g, F, n_starts, C)
        st = max(1, n_starts // 8192)
        S = 0.5 * (LB + UB)[::st]
        x = (X0 + g * np.arange(n_starts, dtype=np.float64))[::st]
        xs = np.exp(np.linspace(math.log(x[0]), math.log(x[-1]), 17))
        Ms = np.array([sum(me.M(t, C)) for t in xs])
        r = S - np.interp(np.log(x), np.log(xs), Ms)
        import resid
        resid.C = C
        Z = Zpred(x, G)
        u = x ** 0.25 / math.sqrt(C)
        b = np.cov(r, Z)[0, 1] / np.var(Z)
        print(f"{k:2d} {C:6.4f} {LB.min() / C:9.5f} {np.mean(r * u):10.4f} {np.std(r * u):10.4f}"
              f" {np.std(Z * u):8.4f} {b:6.2f} {np.std((r - Z) * u):8.4f}", flush=True)
