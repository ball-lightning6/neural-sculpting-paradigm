# Norm and complexity: an overall trend is not a per-function law {#norm-response}

**A preference for smaller norms usually penalizes high-contraction-rate rules more strongly, but one coefficient does not determine every rule's response.** We reanalyze the existing 4-bit catalogue, then sample a selected counterexample pair under fixed-radius and Gaussian measures. The original measure-dependent score is not used to explain itself without an independent comparison.

## Why the earlier Gaussian reference remains informative

The concern was possible circularity: a Gaussian favors smaller norms, so measuring complexity under it and then attributing a simplicity preference to norm penalties might count the same bias twice. **Defining complexity relative to a measure is not contradictory; inferring a cross-measure conclusion from that definition alone would be insufficient.** Changing the measure or fixing the norm provides an independent check.

The [earlier multi-measure and fixed-radius comparisons]({{root}}experiments/e37.html#update-20261027) show relatively robust leading complexity orderings on the measured rule panels, with low-loss contraction also occurring outside Gaussian measures. In the present pair, A remains more probable than B across the measured radii. Earlier broad orderings and the proposed direction of the mechanism therefore need not be discarded because of this subtlety: they have cross-measure support rather than merely restating Gaussian weighting.

This robustness concerns broad orderings in the tested range, **not invariance of absolute K, every rule pair, or every local contraction coefficient**. The present work clarifies that distinction, preserving stable trends while showing how radial weighting and local loss windows can alter particular responses.

## Separate three quantities

- Cost `K=-log₂V` at a fixed loss threshold: how rare the event currently is.
- A window contraction coefficient c: how quickly cost grows as accuracy requirements tighten.
- Response to norm weighting: which rule benefits when parameter sampling changes at a fixed output requirement.

Starting from a unit Gaussian and adding normalized weight `exp(-λr²)` gives the local identity

$$\frac{d}{d\lambda}\log\frac{V_f}{V_g}=-\mathbb E[r^2\mid E_f]+\mathbb E[r^2\mid E_g].$$

This is reference-measure reweighting, not SGD dynamics. Fixed-sphere sampling is a separate measurement.

## A strong catalogue-wide trend, with exceptions

The original protocol uses a 4→16→1 tanh network, 0/1 inputs, and a Gaussian over standardized parameters. There are 1,991 complete symmetry-orbit curves, representing 65,512 functions, each with eight replicas. The window is BCE 0.01→0.001; c uses the existing logit-difficulty coordinate.

| Scope | Rank correlation: c versus conditional mean squared norm |
|---|---:|
| All 1,991 complete curves | 0.994129 |
| 998 curves without internal warnings | 0.996106 |

This is not an independent measurement of Kolmogorov complexity or strict preservation of every pair's order. A counterexample is A=`0x0018`, B=`0x0FFA`: their old Gaussian coefficients are 143.500 and 129.662, yet A has lower conditional mean squared norm at BCE≤0.001. A therefore benefits relative to B from a small increase in the high-norm penalty.

## Measuring the pair at fixed norm

Uniform sampling on each sphere, at the same BCE upper bound 0.001:

| Radius R | A's mass advantage over B / bits | A window coefficient | B window coefficient |
|---|---:|---:|---:|
| 34 | 32.978 | 76.927 | 81.674 |
| 40 | 18.002 | 23.288 | 24.297 |
| 64 | 11.123 | 6.541 | 7.229 |
| 96 | 8.672 | 3.286 | 3.778 |

![Mass and contraction on fixed-radius spheres]({{assets}}figures/norm_response.png)

A is more frequent at all these radii, but its relative advantage decreases with radius. Its full-window sphere coefficient is lower than B's, opposite to the Gaussian-window ordering. An independently strengthened R40 run preserves the direction.

**Window ordering, local ordering, and ordering after radial mixing are distinct.** In the final 0.0016→0.001 segment, R36 shows a signal of faster A contraction, whereas R34/R64/R96 show the reverse. The earlier statement that all spheres share an order applies only to full-window fits, not every loss location. The radius grid also misses much of the Gaussian conditional support at shallower nodes, so it cannot reconstruct the full Gaussian integral.

## Avoiding a circular explanation

Freeze the original Gaussian score before testing its predictions under new norm conditions, and separately report scores remeasured under each new measure. That exposes both successes and exceptions instead of renaming the simpler rule after each outcome. The overall trend survives, but norm and complexity are not defined as identical quantities.

Eighteen formal conditions completed. Two R32 pilots stalled and were not treated as zero mass or impossibility. Independent forward/radius checks passed. Replicas and stronger budgets support the reported trends, not a proof of global mixing. [Numbers and provenance]({{assets}}results.json) · [Source snapshots]({{assets}}sources.zip)
