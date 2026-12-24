"""With M computed from the actual primes p <= sqrt t (SMOOTH=False), the
residual S - M should be the q-side zero term alone:
  A(x) = -(8/log^2 x) sum_rho x^(rho/2) ((1+d)^(rho/2) - 1) / (rho (2-rho)),
whose size is comparable to the noise (the p- and q-side terms cancel in S).
usage: python atest.py k0 k1"""
import math, sys, numpy as np
import mean_exact as me
from resid import grid
me.SMOOTH = False; me.NODES = 17
G = np.load("zeros300.npy")
def Apred(x):
    d = np.log(x) ** 2 / np.sqrt(x); out = np.zeros_like(x)
    for gam in G:
        rho = 0.5 + 1j * gam
        out += 2 * np.real(x ** (rho / 2) * ((1 + d) ** (rho / 2) - 1) / (rho * (2 - rho)))
    return -8 / np.log(x) ** 2 * out
print(" k   sd(r)   sd(A)   corr   slope   sd(r-A)   (units x^-1/4)")
for k in range(int(sys.argv[1]), int(sys.argv[2])):
    x, ub = grid(k)
    sel = np.arange(0, len(x), 16)                 # 256 points
    Mx = np.array([sum(me.M(t)) for t in x[sel]])
    M = np.interp(np.log(x), np.log(x[sel]), Mx)  # exact-prime M varies on scale X/512 at most
    r = ub - M; A = Apred(x); u = x ** 0.25
    b = np.cov(r, A)[0, 1] / np.var(A)
    print(f"{k:2d} {np.std(r*u):7.3f} {np.std(A*u):7.3f} {np.corrcoef(r, A)[0,1]:6.3f} {b:6.2f} {np.std((r-A)*u):8.3f}", flush=True)
