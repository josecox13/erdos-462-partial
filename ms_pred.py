"""Diagonal Montgomery-Soundararajan prediction for the noise of S_C(x).
S ~ sum_p (p/x) N_p, N_p = #{q prime in [x/p, (x+h)/p]}, q >= p.
If the N_p were uncorrelated across p and each had MS variance
  Var N = (H/log y) * (log(y/H) + B)/log y,  B = 1 - gamma - log 2pi,  H = h/p, y = x/p,
then Var S = sum_p (p/x)^2 Var N_p.  Print a = sd * x^{1/4} (and the Poisson value)."""
import math, sys
import numpy as np
sys.path.insert(0, '.')
from window import primes_upto
B = 1 - 0.5772156649 - math.log(2 * math.pi)
P = primes_upto(2 ** 20).astype(float)
for C in (1.0, 0.25, 0.0625):
    for k in (28, 30, 34, 37):
        x = 1.5 * 2 ** k
        h = C * math.sqrt(x) * math.log(x) ** 2
        p = P[P <= math.sqrt(x)]
        H, y = h / p, x / p
        pois = (p / x) ** 2 * H / np.log(y)
        ms = pois * np.maximum(np.log(y / H) + B, 0) / np.log(y)
        print(f"C={C:<6} k={k}  a_Poisson={math.sqrt(pois.sum())*x**0.25:.3f}  a_MSdiag={math.sqrt(ms.sum())*x**0.25:.3f}")
