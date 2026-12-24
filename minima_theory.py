"""Predicted depth of the range minima of S_1 below M_1, in units of x^{-1/4}.
Window sums have correlation r(t) ~ 1 - |t|/h (sliding sum of white-ish noise),
so Pickands' theorem with alpha = 1, H_1 = 1 gives
  P(min over [X,2X) < M - u a x^{-1/4}) ~ 1 - exp(-N u phi(u)),  N = X/h.
Median depth: N u phi(u) = log 2.  a from noise_theory (closed form) and measured."""
import math
from scipy.optimize import brentq
from noise_theory import a_closed, MEAS
phi = lambda u: math.exp(-u * u / 2) / math.sqrt(2 * math.pi)
obs = {28: -.92, 29: -1.77, 30: -1.35, 31: -1.92, 32: -1.74, 33: -1.55, 34: -1.72, 35: -2.02, 36: -2.34, 37: -1.89}
am = {k: a for C, k, a in MEAS if C == 1}
print(" k     N   u_med  depth(a_closed)  depth(a_meas)  observed")
for k, o in obs.items():
    x = 1.5 * 2 ** k; h = math.sqrt(x) * math.log(x) ** 2; N = 2 ** k / h
    u = brentq(lambda u: N * u * phi(u) - math.log(2), 1, 8)
    dm = f"{-am[k]*u:6.2f}" if k in am else "   -  "
    print(f"{k:2d} {N:6.0f}  {u:5.2f}      {-a_closed(1, x)*u:6.2f}          {dm}       {o:6.2f}")
