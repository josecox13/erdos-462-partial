"""Predicted mean of S_C(x)/C from prime sums.

Density near t of composite n with p(n) = p is R(t/p, p)/p, where
  R(y, z) = density near y of integers > 1 with no prime factor < z
          = 1/log y + sum_{z <= q <= sqrt y} R(y/q, q)/q        (exact recursion)
evaluated exactly while u = log y / log z < 4 and by Buchstab, omega(u)/log z,
beyond (those terms are < 1e-3 of the total here).  So the density of p(n)/n is
  a(t) = (1/t) sum_{p <= sqrt t} R(t/p, p),
and the mean of S_C over windows starting at x is
  M(x) = int_x^{x+h} a(t) dt         (Simpson, 3 nodes; h/x <= 0.1 here).
M2 = semiprime part (the 1/log y term at the top level).
Averaged over 16 starts in [2^k, 2^(k+1)).   usage: python mean_exact.py k0 k1 [C]
"""
import math, sys, numpy as np
from theory462 import primes_upto, omega
from scipy.integrate import quad

P = primes_upto(2 ** 21)


SQ = 0.5      # prime density near y is (1 - SQ/sqrt y)/log y  (pi ~ li(y) - li(sqrt y)/2); SQ=0 drops it


def R(y, z):
    ly, lz = math.log(y), math.log(z)
    u = ly / lz
    if u < 2:
        return (1 - SQ / math.sqrt(y)) / ly
    if u >= 4:
        return float(omega(u)) / lz
    i0 = np.searchsorted(P, z)
    i1 = np.searchsorted(P, y ** (1 / 3), side="right")
    i2 = np.searchsorted(P, math.sqrt(y), side="right")
    q = P[max(i0, i1):i2]                       # y/q < q^2: cofactor prime
    s = (1 - SQ / math.sqrt(y)) / ly + float(np.sum((1 - SQ / np.sqrt(y / q)) / (q * np.log(y / q))))
    for qq in P[i0:i1]:
        s += R(y / qq, qq) / qq
    return s


SMOOTH = True  # top-level p-sum as an integral (density (1 - SQ/sqrt u)/log u), so M has no prime fluctuations


def a(t):
    """(semiprime part, rest) of the density of p(n)/n near t."""
    p = P[: np.searchsorted(P, math.sqrt(t), side="right")]
    if SMOOTH:
        lt = math.log(t)
        f = lambda v: math.exp(v) * (1 - SQ * math.exp(-v / 2)) * (1 - SQ / math.sqrt(t / math.exp(v))) / (v * (lt - v))
        semi = quad(f, math.log(2), lt / 2, limit=200, epsrel=1e-10)[0]
    else:
        semi = float(np.sum((1 - SQ / np.sqrt(t / p)) / np.log(t / p)))
    tot = 0.0
    for pi in p[p <= t ** (1 / 3)]:
        tot += R(t / pi, pi) - (1 - SQ / math.sqrt(t / pi)) / math.log(t / pi)
    return semi / t, tot / t


NODES = 3     # Simpson nodes over the window (odd)


def M(x, C=1.0):
    h = C * math.sqrt(x) * math.log(x) ** 2
    ts = x + h * np.linspace(0, 1, NODES)
    wts = np.ones(NODES); wts[1:-1:2] = 4; wts[2:-1:2] = 2
    va = sum(wt * np.array(a(t)) for wt, t in zip(wts, ts))
    return h / (3 * (NODES - 1)) * va


if __name__ == "__main__":
    if len(sys.argv) > 4:
        SQ = float(sys.argv[4])
    C = float(sys.argv[3]) if len(sys.argv) > 3 else 1.0
    for k in range(int(sys.argv[1]), int(sys.argv[2])):
        xs = 2.0 ** k * (1 + (np.arange(16) + 0.5) / 16)
        r = np.mean([M(x, C) for x in xs], axis=0) / C
        print(f"{k:2d}  M2/C={r[0]:.5f}  rest/C={r[1]:.5f}  M/C={r.sum():.5f}", flush=True)
