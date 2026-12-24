# brute-force check of window.py on [2^20, 2^21)
import math, numpy as np
from window import primes_upto
N = 2**22
lpf = np.zeros(N, np.int64)
for p in primes_upto(int(N**0.5)+1):
    m = lpf[p*p::p]; m[m == 0] = p; lpf[p*p::p] = m
w = np.where(lpf > 0, lpf / np.maximum(np.arange(N), 1), 0.0)
F = np.concatenate(([0.0], np.cumsum(w)))
best = 9
for a in range(2**20, 2**21, 7):
    # min over x in (a-1, a]: integers a .. floor(a-1+h(a-1)) (attained as x -> a-1+)
    y = a - 1.0; e = math.floor(y + math.sqrt(y)*math.log(y)**2)
    best = min(best, F[e+1] - F[a])
print("brute min (step 7):", best)
