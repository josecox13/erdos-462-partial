"""Residual S_1(x) - M(x) on the saved grids ub_k_1.npy, against the
linearised explicit-formula prediction (semiprime part; see README):

  Z(x) = -(16/log^2 x) sum_rho x^(rho/2) ((1+d)^(rho/2) - 1) / (rho^2 (2-rho)),  d = h/x,

which for small d is -8C x^(-1/4) Re sum_gamma x^(i gamma/2) 2/(rho(2-rho)).
The prime-square term is inside M (mean_exact.SQ = 0.5), so not added here.

usage: python resid.py k0 k1 [zeros.npy]
"""
import math, sys
import numpy as np
import mean_exact as me

C = 1.0
SHIFT = 14
G = None   # set in __main__


def grid(k):
    X0, X1 = 2 ** k, 2 ** (k + 1)
    g = 2 ** (int(math.log2(C * math.sqrt(X0) * math.log(X0) ** 2)) - SHIFT)
    n_starts = (X1 - X0) // g
    stride = max(1, n_starts // 4096)
    ub = np.load(f"ub_{k}_1.npy").astype(np.float64)
    x = X0 + g * stride * np.arange(len(ub), dtype=np.float64)
    return x, ub


def Zpred(x, G):
    d = C * np.log(x) ** 2 / np.sqrt(x)
    out = np.zeros_like(x)
    for gam in G:
        rho = 0.5 + 1j * gam
        out += 2 * np.real(x ** (rho / 2) * ((1 + d) ** (rho / 2) - 1) / (rho ** 2 * (2 - rho)))
    return -16 / np.log(x) ** 2 * out


if __name__ == "__main__":
    G = np.load(sys.argv[3] if len(sys.argv) > 3 else "zeros300.npy")
    print(" k   bias*x^.25   sd*x^.25   sdZ*x^.25   corr(r,Z)   sd(r-Z)*x^.25")
    for k in range(int(sys.argv[1]), int(sys.argv[2])):
        x, ub = grid(k)
        xs = np.exp(np.linspace(math.log(x[0]), math.log(x[-1]), 17))
        Ms = np.array([sum(me.M(t, C)) for t in xs])
        M = np.interp(np.log(x), np.log(xs), Ms)
        r = ub - M
        Z = Zpred(x, G)
        s = x ** 0.25
        c = np.corrcoef(r, Z)[0, 1]
        print(f"{k:2d}  {np.mean(r * s):9.4f}  {np.std(r * s):9.4f}  {np.std(Z * s):9.4f}"
              f"  {c:9.3f}  {np.std((r - Z) * s):9.4f}", flush=True)
        np.save(f"resid_{k}.npy", np.vstack([x, r, Z]))
