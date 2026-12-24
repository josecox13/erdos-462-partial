"""Smooth prediction for the mean of S_C(x) (composite reading of Erdos #462).

For n near x, P(p(n) = p) = (1/p) * P(n/p has no prime factor < p).
  * p > x^(1/3):  n/p must be prime          -> density 1/log(x/p)
  * p <= x^(1/3): Buchstab, density omega(u)/log p, u = log(x/p)/log p
so the mean of S_C over x is

  M(x) = (h/x) * [ sum_{x^(1/3) < p <= sqrt x} 1/log(x/p)
                   + sum_{p <= x^(1/3)} omega(u_p)/log p ],   h = C sqrt(x) log^2 x.

M2 is the semiprime part only (first sum, extended over all p <= sqrt x).
Asymptotically M(x) = 4C (1 + a/log x + ...); the script prints M/C.
Primes are used exactly up to 2^26 (x <= 2^52); beyond that the prime sum
is replaced by the integral with density 1/log t.
"""
import math, sys
import numpy as np
from scipy.integrate import quad


def omega_table(umax=40.0, du=1e-4):
    """Buchstab omega on [1, umax]: u omega(u) = 1 + int_1^{u-1} omega(t) dt."""
    n = int((umax - 1) / du) + 1
    u = 1 + du * np.arange(n)
    w = np.empty(n)
    k = int(round(1 / du))
    w[: 2 * k + 1] = 1 / u[: 2 * k + 1]          # [1,2]: 1/u
    I = np.zeros(n)                               # I[i] = int_1^{u_i} omega
    for i in range(1, n):
        if i > 2 * k:
            w[i] = (1 + I[i - k]) / u[i]
        I[i] = I[i - 1] + 0.5 * du * (w[i] + w[i - 1])
    return u, w


U, W = omega_table()


def omega(u):
    return np.interp(u, U, W)


def primes_upto(n):
    s = np.ones(n + 1, np.bool_)
    s[:2] = False
    for i in range(2, int(n ** 0.5) + 1):
        if s[i]:
            s[i * i::i] = False
    return np.nonzero(s)[0].astype(np.float64)


P = primes_upto(2 ** 26)


def bracket(x):
    """sum over p <= sqrt x of density, split as (semiprime, rest)."""
    L = math.log(x)
    r = math.sqrt(x)
    if r <= P[-1]:
        p = P[P <= r]
        lp = np.log(p)
        u = (L - lp) / lp
        semi = np.sum(1 / (L - lp))
        f = np.where(u >= 2, omega(u) / lp - 1 / (L - lp), 0.0)
        return semi, float(np.sum(f))
    # integral version: dt/log t
    semi = quad(lambda t: 1 / (math.log(t) * (L - math.log(t))), 2, r, limit=400)[0]
    c = x ** (1 / 3)
    rest = quad(lambda t: (omega((L - math.log(t)) / math.log(t)) / math.log(t)
                           - 1 / (L - math.log(t))) / math.log(t), 2, c, limit=400)[0]
    return semi, rest


if __name__ == "__main__":
    ks = range(int(sys.argv[1]), int(sys.argv[2])) if len(sys.argv) > 2 else range(20, 81, 4)
    print(" k     M2/C      M/C     (M/C-4)*log x")
    for k in ks:
        x = 1.5 * 2.0 ** k
        semi, rest = bracket(x)
        f = math.log(x) ** 2 / math.sqrt(x)
        M2, M = f * semi, f * (semi + rest)
        print(f"{k:3d} {M2:8.5f} {M:8.5f} {(M - 4) * math.log(x):8.3f}")
