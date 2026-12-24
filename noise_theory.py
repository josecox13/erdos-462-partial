"""Predicted noise level of S_C(x) from the bilinear (zero x zero) term.

Decompose dpi = du/log u + dE in both primes of n = pq.  The term bilinear in
dE, with dE(u) = -sum_rho u^(rho-1) du / log u, is, for n near x,

  Bil(x) ~ (4/L^2) sum_{gamma,gamma'} x^{i sigma} ((1+d)^{i sigma} - 1)/(i sigma) / (1 + i(gamma - gamma')),

sigma = (gamma+gamma')/2, L = log x, d = h/x.  Treating the zeros diagonally
(pair correlation is irrelevant here: the phase x^{i gamma'/2} puts the
inner sum at form-factor argument > 1, as in Montgomery-Soundararajan),

  Var Bil = (2C/sqrt x) * <log^2(|sigma|/2pi)> / (L/2)^2,

with <.> the average against 4 sin^2(sigma l/2)/sigma^2, l = log(1+d).
Unclipped this is the closed form

  a(C)^2 = 2C [ (log(1/d) + B)^2 + kappa ] / (L/2)^2,
  B = 1 - gamma_E - log 2pi  (the Montgomery-Soundararajan constant),
  kappa = (2/pi) int_0^oo (sin t/t)^2 log^2 t dt - (1-gamma_E-log 2)^2 = 1.81887.

'Poisson' is the value with the prime spectrum flat: a^2 = 2C.
Measured values: residual sd after removing Z (README, section 3), with a
rough standard error 1/sqrt(2 N_eff), N_eff = 2^k / h(1.5*2^k) independent windows."""
import math
from scipy.integrate import quad

B = 1 - 0.5772156649015329 - math.log(2 * math.pi)
KAPPA = 1.8188655139599664


def D(g):
    return math.log(g / (2 * math.pi)) / (2 * math.pi) if g > 14.134725 else 0.0


def a_closed(C, x):
    L = math.log(x); d = C * L * L / math.sqrt(x)
    return math.sqrt(2 * C * ((math.log(1 / d) + B) ** 2 + KAPPA)) / (L / 2)


def a_clipped(C, x):
    L = math.log(x); d = C * L * L / math.sqrt(x); l = math.log1p(d)
    f = lambda s: D(s) ** 2 * 4 * math.sin(s * l / 2) ** 2 / s ** 2
    cuts = [14.134725] + [10.0 ** j for j in range(2, 12)]
    I = sum(quad(f, cuts[j], cuts[j + 1], limit=2000)[0] for j in range(len(cuts) - 1))
    return math.sqrt(16 / L ** 4 * 2 * math.pi * I) * x ** 0.25


MEAS = [(1, 30, .41), (1, 31, .44), (1, 32, .44), (1, 33, .44), (1, 34, .49), (1, 35, .52),
        (1, 36, .52), (1, 37, .54), (.25, 29, .27), (.0625, 29, .175)]

if __name__ == "__main__":
    print("   C     k  measured  (se)   closed  clipped  Poisson  meas/closed")
    for C, k, a in MEAS:
        x = 1.5 * 2 ** k
        h = C * math.sqrt(x) * math.log(x) ** 2
        se = a / math.sqrt(2 * (2 ** k if C == 1 else 3 * 2 ** 28) / h)
        ac, ak = a_closed(C, x), a_clipped(C, x)
        print(f"{C:6.4g} {k:3d}  {a:7.3f} ({se:.3f})  {ac:6.3f}  {ak:6.3f}   {math.sqrt(2*C):6.3f}   {a/ac:.3f}")
