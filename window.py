"""Erdos #462, composite reading: exact window sums

    S_C(x) = sum_{x <= n <= x + C sqrt(x) log^2 x, n composite} p(n)/n

over every real x in [2^k0, 2^k1), via a segmented least-prime-factor sieve.

For each dyadic range [2^k, 2^{k+1}) the line is cut into cells of length
g = 2^(floor(log2 h(2^k)) - SHIFT).  Exact sums of p(n)/n over each cell are
computed (in float64), and then for every cell start a:

  LB(a) = sum of the cells lying entirely inside [a+g, a-1+h(a-1)]
          <= S_C(x) for every real x in (a-1, a+g-1]      (h is increasing)
  UB(a) = sum of the cells meeting [a, a+h(a)]  >= S_C(a)

so min LB is a rigorous lower bound for S_C on the whole range, and min UB is
an upper bound for the minimum.  The smooth prediction E(x) (see README) is
printed next to them.

usage: python window.py k0 k1 [C] [SHIFT]
"""
import sys, math, time, os
import numpy as np
from numba import njit, prange


def primes_upto(n):
    s = np.ones(n + 1, np.bool_)
    s[:2] = False
    for i in range(2, int(n ** 0.5) + 1):
        if s[i]:
            s[i * i::i] = False
    return np.nonzero(s)[0].astype(np.int64)


@njit(parallel=True, cache=True)
def cell_sums(base, ncell, g, bcells, P):
    """sum of p(n)/n over composite n in [base + c g, base + (c+1) g)."""
    out = np.zeros(ncell)
    B = g * bcells
    nblk = (ncell + bcells - 1) // bcells
    for b in prange(nblk):
        lo = base + b * B
        hi = lo + B
        lpf = np.zeros(B, np.uint32)
        r = int(math.sqrt(hi)) + 2
        for j in range(P.shape[0]):
            p = P[j]
            if p > r:
                break
            s = ((lo + p - 1) // p) * p
            if s < p * p:
                s = p * p
            for m in range(s - lo, B, p):
                if lpf[m] == 0:
                    lpf[m] = p
        c0 = b * bcells
        for c in range(bcells):
            if c0 + c >= ncell:
                break
            acc = 0.0
            off = c * g
            for i in range(off, off + g):
                if lpf[i] != 0:
                    acc += lpf[i] / (lo + i)
            out[c0 + c] = acc
    return out


@njit(cache=True)
def windows(base, g, F, n_starts, C):
    """F = prefix sums of cell sums (F[0] = 0).  Returns per-start LB, UB."""
    LB = np.empty(n_starts)
    UB = np.empty(n_starts)
    for c in range(n_starts):
        a = base + c * g
        y = a - 1.0
        e = y + C * math.sqrt(y) * math.log(y) ** 2        # a-1+h(a-1)
        last = int((e + 1 - base) // g)                     # cells [c+1, last)
        LB[c] = F[last] - F[c + 1]
        y = float(a)
        e = y + C * math.sqrt(y) * math.log(y) ** 2
        lastu = int((e - base) // g) + 1
        UB[c] = F[lastu] - F[c]
    return LB, UB


def expected(x, C, P):
    """E(x) = (h/x) * sum_{p <= sqrt x} 1/log(x/p): semiprime main term."""
    h = C * math.sqrt(x) * math.log(x) ** 2
    q = P[P <= math.isqrt(int(x))]
    return h / x * float(np.sum(1.0 / np.log(x / q)))


def main():
    k0, k1 = int(sys.argv[1]), int(sys.argv[2])
    C = float(sys.argv[3]) if len(sys.argv) > 3 else 1.0
    SHIFT = int(sys.argv[4]) if len(sys.argv) > 4 else 14
    P = primes_upto(math.isqrt(2 ** (k1 + 1)) + 10)
    print(f"C={C} SHIFT={SHIFT}")
    print(" k   g      minLB      minUB   x_min           E(x_min)  mean     sd       E(mid)")
    for k in range(k0, k1):
        t = time.time()
        X0, X1 = 2 ** k, 2 ** (k + 1)
        hmax = C * math.sqrt(X1) * math.log(X1) ** 2
        g = 2 ** (int(math.log2(C * math.sqrt(X0) * math.log(X0) ** 2)) - SHIFT)
        bcells = max(1, 2 ** int(os.environ.get('BLOCKLOG', '22')) // g)
        n_starts = (X1 - X0) // g
        ncell = n_starts + int(hmax // g) + 3
        ncell = ((ncell + bcells - 1) // bcells) * bcells
        cs = cell_sums(X0, ncell, g, bcells, P)
        F = np.concatenate(([0.0], np.cumsum(cs)))
        LB, UB = windows(X0, g, F, n_starts, C)
        i = int(np.argmin(LB))
        xm = X0 + i * g
        np.save(f"cells_{k}.npy", cs)          # reusable for any C' <= C
        stride = max(1, n_starts // 4096)
        np.save(f"ub_{k}_{C:g}.npy", UB[::stride][:4096].astype(np.float32))
        np.save(f"ubx_{k}_{C:g}.npy", np.stack([X0 + g * stride * np.arange(min(4096, len(UB[::stride])), dtype=np.float64),
                                               UB[::stride][:4096]]))
        dens = 0.5 * (LB.mean() + UB.mean())   # mean of S_C over the range, to within (UB-LB)/2
        print(f"{k:2d} {g:6d} {LB.min():9.5f} {UB.min():9.5f} {xm:15d} {expected(xm, C, P):8.5f}"
              f" {UB.mean():8.5f} {UB.std():8.5f} {expected(1.5 * X0, C, P):8.5f} avg={dens:.5f}"
              f"  [{time.time() - t:.0f}s]", flush=True)
        del LB, UB, F, cs


if __name__ == "__main__":
    main()
