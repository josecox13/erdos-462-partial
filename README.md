# Erdős Problem #462 — composite reading: exact window sums to 2^40, the second-order mean and the noise law

José Bernabeu Navarrete (with Claude). Status of the problem: **open**. Nothing here is an unconditional proof; this repository contributes

1. an exact computation of the composite window sum for **every real x in [2^28, 2^40)** (about 2.7·10⁸ to 1.1·10¹²) with C = 1, giving a rigorous lower bound in each dyadic range;
2. an explicit formula M_C(x) for the mean of the window sum that matches the data to ≤ 10⁻³, and its expansion **M_C(x) = 4C + 32C/log²x + O(C x^{-1/6})**, a second-order term beyond the known 4C + O(1/log x);
3. an explicit-formula description of the fluctuations: a linear term in the zeros of ζ of size ≍ x^{-1/4}, in which the contributions of the smaller and the larger prime factor cancel to leading order, plus a residual noise of size ≈ 0.4–0.6·x^{-1/4} (C = 1), well below the Poisson value, whose level is predicted from the zero–zero term with the Montgomery–Soundararajan constant (§3b);
4. the resulting conjecture **S_C(x) = M_C(x) + O(x^{-1/4+ε})**, where M_C(x) = 4C + 32C/log²x + …, uniformly in x, which refines Zhang's Conjecture 1.8 (S_C(x) = 4C + o(1)) and implies S_C(x) > 4C for all large x.

## The problem

Let p(n) be the least prime factor of n. Erdős asked whether, for some C > 0 and all large x,

  Σ_{x ≤ n ≤ x + C√x (log x)²} p(n)/n ≫ 1.

Read literally (all n), a single prime in the window contributes 1, and the question is about primes in short intervals (yes under RH by Carneiro–Milinovich–Soundararajan). The *composite reading* restricts to composite n:

  **S_C(x) = Σ_{x ≤ n ≤ x + h(x), n composite} p(n)/n,  h(x) = C√x (log x)²,  natural log.**

Known (as summarised on erdosproblemaday.com, problem 462, and in the papers):

* Zhang, arXiv:2608.24930: Σ_{n<x composite} p(n)/n ~ 8√x/log²x; the mean of S_C(x) over x ≤ X is 4C + O_C(1/log X) (Thm 1.3); the second moment of S_C − 4C is O_C(1) (Thm 1.4); Conjecture 1.8: S_C(x) = 4C + o(1) uniformly.
* Martins (Zenodo 24431352, verified PARTIAL on the site): under RH, S_C(x) ≥ min{C/54, C²/K} and |S_C(x) − 4C| ≤ K′√C; under a pair-correlation-type variance hypothesis, Zhang's conjecture.
* Henriksson (Zenodo 24422158, verified as RH-conditional): under RH, C = 384 works for x ≥ 9.6·10³⁷.
* The site checked the composite sum numerically for C = 1 and 10⁶ ≤ x ≤ 10⁹ (no values published).

## 1. Exact computation for every real x in [2^28, 2^40)

`window.py` runs a segmented least-prime-factor sieve (numba, 16 threads) and computes, in float64, the exact sum of p(n)/n over composite n in cells of length g = 2^(⌊log₂ h(2^k)⌋ − 14) (so g/h ≤ 2^-14). For every cell start a it records

* LB(a) = sum over the cells lying entirely in [a+g, a−1+h(a−1)]. Since h is increasing, every real x ∈ (a−1, a+g−1] has [x, x+h(x)] ⊇ that range, so **LB(a) ≤ S_C(x) for all such x**, and min LB is a rigorous lower bound for S_C on the whole range (up to float64 rounding, which is < 10⁻¹⁰ here);
* UB(a) = sum over the cells meeting [a, a+h(a)] ≥ S_C(a), so min UB bounds the true minimum from above.

The code was checked against a brute-force computation on [2^20, 2^21) (`check_small.py`).

C = 1:

| range | min over all real x (LB) | min UB | location of min | mean of S₁ (UB) | smooth mean M₁ |
|---|---|---|---|---|---|
| [2^28, 2^29) | 4.13094 | 4.13115 | 5.273e+08 | 4.14175 | 4.14217 |
| [2^29, 2^30) | 4.11762 | 4.11795 | 9.048e+08 | 4.12924 | 4.13013 |
| [2^30, 2^31) | 4.10826 | 4.10843 | 2.140e+09 | 4.11861 | 4.11912 |
| [2^31, 2^32) | 4.09796 | 4.09820 | 4.104e+09 | 4.10869 | 4.10911 |
| [2^32, 2^33) | 4.09164 | 4.09180 | 7.801e+09 | 4.09959 | 4.10008 |
| [2^33, 2^34) | 4.08429 | 4.08455 | 1.714e+10 | 4.09154 | 4.09193 |
| [2^34, 2^35) | 4.07828 | 4.07859 | 3.181e+10 | 4.08427 | 4.08462 |
| [2^35, 2^36) | 4.07170 | 4.07190 | 6.606e+10 | 4.07776 | 4.07806 |
| [2^36, 2^37) | 4.06628 | 4.06658 | 1.289e+11 | 4.07196 | 4.07214 |
| [2^37, 2^38) | 4.06214 | 4.06232 | 2.691e+11 | 4.06664 | 4.06683 |
| [2^38, 2^39)* | 4.05689 | 4.05791 | 5.092e+11 | 4.06212 | 4.06205 |
| [2^39, 2^40)* | 4.05237 | 4.05372 | 1.097e+12 | 4.05796 | 4.05775 |

\* Computed with `window_ckpt.py` and coarser cells (g/h ≤ 2^-12) to fit in memory, so LB is looser there (by ≈ 0.001).

So **S₁(x) ≥ 4.052 for every real x ∈ [2^28, 2^40)** (2.7·10⁸ to 1.1·10¹²), and S₁ ≥ 4.062 on [2^28, 2^38). The minimum is about 1.3% above 4 at the top of the range. The minimum in each range sits near the top of the range (where the mean is smallest), 1–2.4·x^{-1/4} below the smooth mean there (§2).

## 2. The mean, to second order

For n near t, P(p(n) = p) = R(t/p, p)/p, where R(y, z), the density near y of integers > 1 free of primes < z, satisfies R(y, z) = (1 − ½y^{-1/2})/log y + Σ_{z ≤ q ≤ √y} R(y/q, q)/q. The factor 1 − ½y^{-1/2} is the prime-square correction π(y) ≈ li(y) − ½li(√y); `mean_exact.py` evaluates R exactly while log y/log z < 4 and by Buchstab's ω beyond. The density of p(n)/n near t is a(t) = t^{-1} Σ_{p ≤ √t} R(t/p, p), and the mean of S_C over windows starting at x is

  **M_C(x) = ∫_x^{x+h} a(t) dt.**

Two points matter at this scale:

* the window is not thin (h/x = C log²x/√x is 1.3% at 2^30 and 0.2% at 2^38), so the weight 1/n must be integrated over the window. Using h·a(x) instead overestimates by ≈ h/(2x);
* for the comparison with the fluctuations below, the top-level sum over p ≤ √t must be replaced by the integral with density (1 − ½u^{-1/2})/log u. With the actual primes, M picks up half of the zero oscillation (see §3).

The mean of UB and the smooth M₁ differ by at most 9·10⁻⁴ in every range (table above; UB is biased upwards by up to 5·10⁻⁴). The minima against M₁ at the same point:

| range | M₁ at the minimum | min − M₁(x_min) | in units of x^{-1/4} |
|---|---|---|---|
| 2^28 | 4.13699 | -0.0061 | -0.92 |
| 2^29 | 4.12780 | -0.0102 | -1.77 |
| 2^30 | 4.11452 | -0.0063 | -1.35 |
| 2^31 | 4.10555 | -0.0076 | -1.92 |
| 2^32 | 4.09750 | -0.0059 | -1.74 |
| 2^33 | 4.08858 | -0.0043 | -1.55 |
| 2^34 | 4.08235 | -0.0041 | -1.72 |
| 2^35 | 4.07568 | -0.0040 | -2.02 |
| 2^36 | 4.07019 | -0.0039 | -2.34 |
| 2^37 | 4.06477 | -0.0026 | -1.89 |
| 2^38 | 4.06056 | -0.0027 (min UB) | -2.24 |
| 2^39 | 4.05598 | -0.0023 (min UB) | -2.31 |

**Expansion.** The semiprime part is (h/x)∫_2^{√x} du/(log u log(x/u)) to first order. With u = √x e^{-s},

  ∫_2^{√x} du/(log u · log(x/u)) = (4√x/log²x) ∫_0^∞ e^{-s} (1 − 4s²/log²x)^{-1} ds + … = (4√x/log²x)(1 + 8/log²x + O(log⁻⁴x)),

so the semiprime part is 4C(1 + 8/log²x + O(log⁻⁴ x)). **There is no 1/log x term.** Products of three or more primes contribute O(C x^{-1/6}) (the range p ≤ x^{1/3}), the prime-square correction contributes −O(C x^{-1/4}), and the window thickness contributes O(C² log² x/√x). Hence

  **M_C(x) = 4C + 32C/log²x + O(C x^{-1/6}).**

The script `theory462.py` confirms the 32: (M₂/C − 4)·log²x = 32.0 at x = 2^80. In the computed range the x^{-1/6} term is not yet small. For example, it is 0.03 of the excess 0.074 at 2^36.

## 3. Fluctuations: the explicit formula, and a cancellation

Write the semiprime part as a double sum over primes p ≤ q with pq ∈ [x, x(1+d)], d = h/x, weight 1/q. Insert the explicit formula dθ(u) = (1 − u^{-1/2} − Σ_ρ u^{ρ−1}) du in one prime at a time, keeping the other at its mean density. This linearisation is a heuristic. The exact integrals over the edge of the region (the line p = q and the two hyperbolas) give:

* from the smaller prime p: −(4/log²x) Σ_ρ x^{ρ/2} · 2((1+d)^{ρ/2} − 1)/ρ²;
* from the larger prime q: −(4/log²x) Σ_ρ x^{ρ/2} · 2((1+d)^{ρ/2} − 1)/(ρ(2−ρ)).

For small d these are ≈ −4C x^{-1/4} Σ_γ x^{iγ/2}/ρ and ≈ −4C x^{-1/4} Σ_γ x^{iγ/2}/(2−ρ). Since 1/ρ + 1/(2−ρ) = 2/(ρ(2−ρ)) ≈ −2/γ², **the two sides cancel to leading order**. The total linear term

  **Z(x) = −(16/log²x) Σ_ρ x^{ρ/2} ((1+d)^{ρ/2} − 1)/(ρ²(2−ρ))**

converges absolutely. Its size is only ≈ 0.05–0.09·x^{-1/4} for C = 1, because the first zero gives 2/|ρ(2−ρ)| ≈ 0.01.

Tests (`resid.py`, `atest.py`, `noise_c.py`, first 300 zeros):

* **The cancellation is real.** With M computed from the actual primes p (which puts the p-side term into M), the residual S − M is predicted to be the q-side term alone, of size ≈ 0.7·x^{-1/4}. Measured in units of x^{-1/4}:

  | range | sd(residual) | sd(predicted q-side term) | correlation | slope | sd after subtracting |
  |---|---|---|---|---|---|
  | 2^30 | 0.761 | 0.692 | 0.828 | 0.91 | 0.418 |
  | 2^33 | 0.785 | 0.676 | 0.804 | 0.92 | 0.465 |

  After subtracting, the sd is the noise level found with the smooth M (0.41 and 0.44). With no fitted parameters, the zeros of ζ account for about two thirds of the variance of this residual.
* With the smooth M, the residual is Z plus noise. Z is too small to be detected in a single range, because the slope's standard error is ≈ 0.5. The regression slopes of the residual on Z, range by range, are 1.03, 0.98, 1.01, 1.01, 1.13, 0.60, 1.05, 1.25 for 2^30, …, 2^37 (prediction: 1).
* **Noise.** The residual after removing the zero term has sd ≈ a(C)·x^{-1/4} with a(1) = 0.41, 0.44, 0.44, 0.44, 0.49, 0.52, 0.52, 0.54 on the ranges 2^30, …, 2^37, and a(1/4) ≈ 0.27, a(1/16) ≈ 0.175 on 2^28–2^30. This is far below the Poisson value √(2C)·x^{-1/4} of the semiprime part, and below the Cramér model, whose value is larger by a factor √log x. It decays more slowly than √C (roughly C^{0.3}), and it grows slowly with x. This is the analogue, for products of two primes, of the Montgomery–Soundararajan reduction of the variance of primes in short intervals. §3b gives a heuristic formula for a(C).

## 3b. The noise level, predicted (heuristic)

Decompose dπ = du/log u + dE in both primes of n = pq. The term linear in dE is Z (above). The term bilinear in dE, with dE(u) = −Σ_ρ u^{ρ−1}du/log u, is, for n near x (u = √x e^{−s}, log u log(n/u) ≈ L²/4, L = log x),

  Bil(x) ≈ (4/L²) Σ_{γ,γ′} x^{iσ} ((1+d)^{iσ} − 1)/(iσ) · 1/(1 + i(γ − γ′)),  σ = (γ + γ′)/2.

Treat the zeros diagonally. Pair correlation does not enter: the phase x^{iγ′/2} puts the inner sum at form-factor argument ½L/log(γ/2π) > 1, which is the Montgomery–Soundararajan regime F = 1. With zero density log(|γ|/2π)/2π this gives

  **Var Bil ≈ (2C/√x) · [(log(1/d) + B)² + κ] / (log √x)²,  d = h/x,**

with

  B = 1 − γ_E − log 2π = −1.4147, the Montgomery–Soundararajan constant,
  κ = (2/π)∫₀^∞(sin t/t)² log²t dt − (1 − γ_E − log 2)² = 1.81887.

As a check, the same computation in one variable reproduces exactly the Montgomery–Soundararajan variance H(log(y/H) + B) of primes in short intervals. Replacing log(|γ|/2π) by log √x gives the Poisson value 2C/√x. So the reduction comes from the zero density at height ≈ 1/d being log(1/d) ≈ log √x − log(C log²x) instead of log √x. It is a finite-x effect: a(C)/√(2C) → 1, but only like 1 − log(C log²x)/log √x.

Against the measured noise (`noise_theory.py`, output in `noise_theory_out.txt`; se is a rough standard error from the number of independent windows):

| C | range | measured a | (se) | predicted a | Poisson √(2C) |
|---|---|---|---|---|---|
| 1 | 2^30 | 0.41 | 0.04 | 0.448 | 1.414 |
| 1 | 2^31 | 0.44 | 0.04 | 0.468 | 1.414 |
| 1 | 2^32 | 0.44 | 0.03 | 0.487 | 1.414 |
| 1 | 2^33 | 0.44 | 0.03 | 0.505 | 1.414 |
| 1 | 2^34 | 0.49 | 0.03 | 0.522 | 1.414 |
| 1 | 2^35 | 0.52 | 0.02 | 0.539 | 1.414 |
| 1 | 2^36 | 0.52 | 0.02 | 0.556 | 1.414 |
| 1 | 2^37 | 0.54 | 0.02 | 0.572 | 1.414 |
| 1 | 2^38 | 0.58† | 0.02 | 0.587 | 1.414 |
| 1 | 2^39 | 0.59† | 0.01 | 0.602 | 1.414 |
| 1/4 | 2^28–2^30 | 0.27 | 0.01 | 0.303 | 0.707 |
| 1/16 | 2^28–2^30 | 0.175 | 0.004 | 0.198 | 0.354 |

With no fitted parameter, this reproduces the factor 2.5–3 reduction below Poisson, the slow growth with x and the dependence on C. † From the UB grid, without subtracting Z (which is small). The measured values are 2–11% lower, which may be an O(1/log x) correction not computed here.

**Depth of the minima.** A sliding window sum has correlation r(t) ≈ 1 − |t|/h. Pickands' theorem (α = 1) then gives P(min_{[X,2X)} S < M − u·a·x^{-1/4}) ≈ 1 − exp(−N u φ(u)), with N = X/h. The median depth u·a (`minima_theory.py`, `minima_theory_out.txt`), in units of x^{-1/4}:

| range | 2^28 | 2^29 | 2^30 | 2^31 | 2^32 | 2^33 | 2^34 | 2^35 | 2^36 | 2^37 |
|---|---|---|---|---|---|---|---|---|---|---|
| predicted | −1.16 | −1.26 | −1.37 | −1.47 | −1.58 | −1.69 | −1.80 | −1.90 | −2.01 | −2.12 |
| observed | −0.92 | −1.77 | −1.35 | −1.92 | −1.74 | −1.55 | −1.72 | −2.02 | −2.34 | −1.89 |

On average the prediction is −1.64 and the observation −1.72. The scatter of ±0.4 is that of an extreme value.

**Blind prediction** (recorded in commit history before the computation finished). The true minimum of S₁ (C = 1) is predicted to be ≈ **4.058** on [2^38, 2^39) and ≈ **4.0545** on [2^39, 2^40), with scatter ≈ ±0.0005. The same recipe gives 4.0618–4.0623 on [2^37, 2^38), where the observed value is 4.06214.

**Outcome.** The computation finished after the prediction was committed (commit 96ee955). The true minimum lies in the rigorous bracket [min LB, min UB]:

| range | committed prediction | bracket of the true minimum | x_min | recipe evaluated at the observed x_min | depth at x_min, predicted / observed (units x^{-1/4}) |
|---|---|---|---|---|---|
| [2^38, 2^39) | 4.058 ± 0.0005 | [4.05689, 4.05791] | 5.09e11 | 4.05790 | −2.24 / −2.24 |
| [2^39, 2^40) | 4.0545 ± 0.0005 | [4.05237, 4.05372] | 1.097e12 | 4.05368 | −2.35 / −2.31 |

- For 2^38 the committed value is consistent with the bracket.
- For 2^39 it is 0.0008 above the bracket. The minimum fell at the very end of the range, x = 0.998·2^40, where M₁ is 0.0001–0.0006 lower than at the points 1.6–1.95·2^k used for the prediction.
- In both ranges the depth below M₁ at the observed location is exactly as predicted.

## 4. Conjecture

> **Conjecture.** For each fixed C > 0, uniformly in x ≥ 3,
>  S_C(x) = M_C(x) + O_{C,ε}(x^{-1/4+ε}),
> where M_C(x) = 4C + 32C/log²x + O(C/log⁴x) + O(C x^{-1/6}) is the smooth mean of §2. The x^{-1/6} term comes from n with p(n) ≤ x^{1/3}, and it is positive. In particular S_C(x) > 4C for all large x, and min_{X≤x<2X} S_C(x) = M_C(2X) − O_ε(X^{-1/4+ε}).

The data are consistent with this. Each range minimum lies 1–2.4·x^{-1/4} below M₁ at the location of the minimum (0.0026–0.010 in absolute terms), which is what ≈ 3–4 standard deviations of the noise give over a few hundred independent windows. The conjecture would answer the composite reading for every C > 0 with an explicit constant. Proving any uniform lower bound unconditionally requires products of two primes near √x in every window of length C√x log²x. That is as far out of reach as the site says ("a lower bound, for every window, on products of two primes of size √x").

## Files

* `window_ckpt.py`: the same computation in resumable chunks (used for 2^38–2^40; output `run_ckpt.txt`).
* `window.py`: the exact computation. Run `python window.py k0 k1 [C] [SHIFT]`. It writes the cell sums to `cells_k.npy` and a 4096-point grid of UB to `ub_k_C.npy`.
* `check_small.py`: brute-force check on [2^20, 2^21).
* `mean_exact.py`: M_C(x), from exact prime sums (switches SQ, SMOOTH, NODES).
* `theory462.py`: Buchstab version and the large-x expansion (to 2^80).
* `resid.py`, `atest.py`, `noise_c.py`: residuals against the zero sums.
* `run_34_40.txt` (the first runs for 2^38 and 2^39 were stopped by the machine's memory limit and redone with `window_ckpt.py`), `mean_*.txt`, `table_out.txt`, `atest_*.txt`: raw outputs.
* `zeros300.npy`: the first 300 zeros of ζ (mpmath).
* `noise_theory.py`, `minima_theory.py`: predicted noise level and minima depth (§3b); `ms_pred.py`: the naive per-prime Montgomery–Soundararajan estimate, which ignores the correlations between different p and overestimates.
