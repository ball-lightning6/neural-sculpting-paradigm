# How Static Volume Selects Internal Implementations

Give a network all 16 answers on four-bit inputs. At mean binary cross-entropy (BCE) below 0.004, even a single wrong sign is impossible: one such row would cost at least $\ln 2/16\approx 0.0433$ on average. What still needs to change if the threshold falls to 0.001?

One plausible answer is that **the hidden layer has finished the computation, and the last layer just needs to express more confidence**. We can test that idea. Why does the volume for a fixed rule sometimes [contract almost exponentially](#plateau)? Can we [compute Neural K from internal representations](#representation-cost)? How do parts of a network [share the cost of higher precision](#pressure)? Can that selection predict [features learned in actual training](#mnist)?

**December 24 update:** [From spherical volume to SGD norms](#sgd-norm) · [Why calibrate the Gaussian?](#norm-prior) · [Layer split](#norm-layers) · [Optimizer and initialization](#norm-controls)

**December 21 update:** [Joint feasibility and arithmetic tensor geometry](#shared-feasibility) · [Coordination cost](#coordination) · [Fixed-budget boundary](#edge-cost) · [Simplicity bias in logic gates](#logic-gates) · [Epilogue on language models](epilogue.html)

**December 20 update**: [Sharing and four-bit tests](#sharing-model) · [Representation and headroom](#resources) · [Five-bit forecast](#five-bit) · [1D CNN](#cnn-window) · [Rankings](#ordering) · [Rule duels](#duel-depth) · [Feature learning and interpretability](static-features.html)

> **Mathematical contributions.** GPT-6.3 Astra led the later mathematical formalization on this page. The author has not reviewed it in full. See [roles and plans for further work](#derivations).

## With all answers fixed, how far can the readout go alone? {#freeze}

We resampled 1,992 classes of complete four-bit rules, identifying input permutations and global label inversion. Weighting each class by its orbit size covers 65,536 truth tables. The 4→16→1 tanh network had independent Gaussian weights and biases with standard deviations 1/2 and 1/4 in its two layers. We ran 4 independent sequential Monte Carlo (SMC) pools of 256 particles per class.

We drew 8 solutions per pool at 0.001 and traced their ancestors at 0.004. We froze the earlier hidden features but allowed the **entire readout direction and bias** to change, subject only to a norm budget. How much budget would make the old features sufficient at the new threshold?

| Readout budget with earlier features frozen | Fraction reaching 0.001, weighted by rule |
|---|---:|
| At most the norm of the corresponding later readout | 0.0503% |
| Increase that cap by another 10% | 62.03% |

Of 63,744 unweighted pairs, 67 admitted a feasible readout. For the other 63,677, a numerical lower bound on the best BCE exceeded the target. Particles can share ancestors; these were not independent training runs. Meanwhile, hidden feature similarity across independent pools, measured by centered kernel alignment (CKA), averaged 0.956. [Counts by class](assets/static_volume/freeze.csv)

**Similar features can differ sharply in how efficiently they support larger margins.** With no norm limit, a correctly separating readout can always be amplified. At the budget the later solutions actually used, most earlier representations fell short. Neither the answers nor feature similarity alone establish that the internal solution has stabilized.

## From Neural K to selection within a function {#selection}

Fix a dataset $D$, an architecture, and a reference measure $\mu$. Let $V$ be the parameter mass with loss at most $\epsilon$, and let $t$ measure precision depth:

$$
V(t)=\mu\{L_D\le e^{-t}\},\qquad t=-\ln\epsilon,\qquad
\kappa(t)=-\frac{d\ln V}{dt}.
$$

For a complete truth table, $K=-\log_2 V$ is the [Neural K-profile](theory-core.html) for this protocol; $\kappa$ is its slope against $-\log_2\epsilon$. **Cost and slope are distinct.** When the slope is nearly constant over an interval, each halving of the threshold retains about the same fraction, $2^{-\kappa}$. Contraction is approximately exponential in $t$, or a power law in the raw BCE threshold.

Divide the parameters into a backbone $H$ and a readout. Write $v_H(t)$ for the probability of passing the threshold when drawing the readout from its conditional reference distribution given the backbone. Then

$$
V(t)=\int v_H(t)\,\mu_H(dH),\qquad
Q_t(dH)=\frac{v_H(t)\,\mu_H(dH)}{V(t)}.
$$

The first expression asks **how much mass passes**. The second asks **which features passing networks tend to use**. Both the abundance of a backbone and the fraction of readouts that work with it matter. We compare static populations at different thresholds without tracking a network along a trajectory.

With partial training data we can first group solutions by their predictions on unseen inputs. A shortcut that becomes infeasible loses all its mass. For two fixed groups that remain feasible, with passing masses $V_i,V_j$,

$$
\frac{d}{dt}\ln\frac{V_i}{V_j}=\kappa_j-\kappa_i .
$$

The more slowly contracting group gains relative share. With all answers specified, selection can continue **within the same function**. Neither a permanent winner nor straight cost curves are required.

## Why a window of near-exponential contraction? {#plateau}

This section concerns an empirical pattern over a finite interval. Checking the numbers and reviewing the derivations are separate tasks.

### Two changes that can be measured separately {#curvature}

Write $k_H=-\partial_t\ln v_H$. Where the group masses are positive, differentiation and integration commute, and no moving-boundary terms are omitted, $\kappa=\mathbb E_{Q_t}k_H$. Differentiating the conditional distribution gives

$$
\frac{d\kappa}{dt}
=\mathbb E_{Q_t}[\partial_t k_H]
-\operatorname{Var}_{Q_t}(k_H).
$$

The first term measures how fast the readout cost steepens on average if each backbone is held fixed. The second comes from changing shares. Backbones with above-average slopes lose share to those with lower slopes. Larger disparities give this reselection a larger effect.

The identity does not force these terms to be close. **Why might they nearly cancel?** We can make the room for improvement an explicit control.

### A two-point model with a movable cap {#two-points}

Two oppositely labeled examples have hidden features $h_\pm=(\sqrt{1-a^2},\pm a)$. Both have unit length. Only the second coordinate distinguishes them. The strength $a$ follows a half-normal distribution of scale $s$, truncated to $[0,A]$ with $A\le1$. Both readout weights are independent standard normals.

Let $q=-\ln(\exp(\epsilon)-1)$, the signed margin needed if both margins are equal. At low loss $q\approx t$. For fixed $a$, the common coordinate helps one row and hurts the other. By convexity of BCE, the least-norm readout assigns zero weight to the common coordinate and $q/a$ to the distinguishing coordinate. The minimum Gaussian energy at that strength is exactly

$$
\frac12\left(\frac a s\right)^2+\frac12\left(\frac q a\right)^2
=\frac q s+\frac12\left(\frac a s-\frac q a\right)^2 .
$$

Amplifying the readout alone costs quadratically in $q$. When both sides can adjust, the interior optimum is $a_*=\sqrt{sq}$. Both standardized strengths grow as a square root, so **the leading energy is linear in $q$**. This predicts a slope near $1/s$. Minimum energy is not negative log volume: we still have to account for nearby solutions.

Away from the cap, when mass is concentrated, expanding the square around $a_*$ gives a standard deviation near $s/2$. The center moves but the spread barely changes. With $k_a\approx q/a^2$, the same scale gives

$$
\mathbb E[\partial_t k_a]\approx\frac{1}{sq},\qquad
\operatorname{Var}(k_a)\approx
\left(\frac{2q}{a_*^3}\right)^2\frac{s^2}{4}
=\frac{1}{sq}.
$$

This explains the cancellation in this model: both terms depend on the same balance point and the spread around it. The following probability integral over both readout weights and $a$ uses the actual mean BCE constraint. **It does not impose equal margins.**

![As the reselection term fades, the contraction slope leaves its plateau in the two-point model](assets/static_volume/window_en.png)

*Figure 1. With s = 0.07 and A = 1, the dashed horizontal line is the plateau predicted by minimum energy. The vertical lines mark where the optimum reaches the cap. Both terms on the right were computed separately, not inferred from the total curve.*

| Mean BCE limit | Mean strength ± standard deviation | Fixed term | Reselection | Slope |
|---|---:|---:|---:|---:|
| 0.01 | 0.5757 ± 0.0355 | 2.945 | 3.049 | 14.42 |
| 0.001 | 0.7028 ± 0.0354 | 2.007 | 2.033 | 14.30 |
| About 4.54 × 10⁻⁵ | 0.8445 ± 0.0356 | 1.397 | 1.423 | 14.23 |
| 10⁻⁸ | 0.9939 ± 0.0059 | 1.009 | 0.052 | 18.71 |

The fixed term also falls as the plateau ends. **The supply of more efficient alternatives narrows**, and the reselection term falls faster. The readout is unbounded, so solutions remain feasible, but their cost accelerates.

When the cap moves to $A$, the optimum should reach it near $q_c=A^2/s$. We mark the transition when the ratio of reselection to fixed terms falls to $1-2/\pi$, the variance fraction of a normal distribution truncated at its center. Across 8 settings with two scales and four caps, the maximum relative discrepancy from integration was **2.22%** for the location, not for the whole curve. [103 thresholds](assets/static_volume/window.csv) · [Cap interventions](assets/static_volume/caps.csv)

### What carries over? {#limits}

Let $G$ denote squared effective gain supplied by the backbone ($a^2$ above). When a single gain summarizes the dominant solutions, a common margin dominates Gaussian readout cost, and the mass concentrates near low-cost solutions, a useful model is

$$
-\ln V_f\ \approx\ \min_{G>0}\left\{I_f(G)+\frac{q^2}{2G}\right\}.
$$

$I_f(G)$ is the statistical cost of supplying that gain. If it is approximately $C_f+c_fG$ over an interval, the optimal $G$ grows nearly in proportion to $q$, and total cost is close to $C_f+\sqrt{2c_f}\,q$. This is a sufficient mechanism, not something one can infer from a plateau alone. Below we test it with measurements independent of the full volume curve.

Here, stability of representation means that a pattern of coordination is approximately preserved at a prespecified scale of observation. In the example, it is the spread around a moving center. That pattern needs its own measurement, independent of slope stability.

A counterexample comes from complete three-bit tables in Gaussian networks with three hidden layers of width 16. We measured slopes from BCE 0.01 to 0.001 and from 0.001 to 0.00001, normalizing by each interval's log span. We took the late-to-early ratio per rule, then averaged equally over six nonconstant tasks:

| Activation | Last two hidden matrices independent | Last two hidden matrices tied |
|---|---:|---:|
| tanh | 1.020 | 1.037 |
| ReLU | 0.798 | 0.782 |

At the same unrolled depth, ReLU contracted more slowly in the later interval. Sharing alone does not guarantee a plateau. On a fixed norm sphere there may also be a hard limit on achievable margin. [Per-task slopes, including constants separately](assets/static_volume/depth.csv)

## How sharing the load can produce a straight segment {#sharing-model}

Suppose the main training rows all need larger signed margins. Doubling the readout alone quadruples its Gaussian energy cost. If the hidden signal and the readout can each grow by $\sqrt{2}$, their product still doubles, but each quadratic cost only doubles. **Pressure balance allows the extra cost on one side to be offset by savings on the other.** The question is how long that exchange remains available.

One example accounts for the entire probability. Let $X,Y$ be independent two-dimensional standard Gaussian vectors. Rotate them to the independent pair $(X+Y)/\sqrt{2}$ and $(X-Y)/\sqrt{2}$. The dot product is half the difference of the two squared lengths, hence the difference of independent exponentials with mean 1. For $q\ge0$,

$$
\Pr(X^\top Y\ge q)=\int_0^\infty e^{-(q+s)}e^{-s}\,ds=\tfrac12 e^{-q}.
$$

That calculation includes the volume over directions. An ordinary tanh unit cannot grow indefinitely. Another possibility is to **bring more suitable computations into play at once**. Suppose $k$ groups of features can coexist, each supplying about $r^2$ of squared gain along the same training demands at an extra negative log probability of about $c$. Ignoring changes in interference and multiplicity, and treating the count as continuous, gives

$$
F(q,k)\simeq ck+\frac{q^2}{2kr^2},\quad
k_*=\frac{q}{r\sqrt{2c}},\quad F(q,k_*)\simeq\frac{\sqrt{2c}}{r}q .
$$

The first term pays for organizing the features, the second for reading them out. Near the optimum, one more group costs as much as it saves the readout. While that exchange remains available, equal increases in demand call for roughly equal numbers of additional groups and multiply the volume by roughly the same fraction. This is a **conditional physical explanation**. Gains available only in mutually exclusive networks cannot be added.

Why can this be robust? In the same leading-cost model, replace the gain cost by $I_f(G)=C+cG^p$ with $c,p>0$. An interior optimum satisfies $G_*^{p+1}=q^2/(2cp)$. The slope of total cost against margin then scales as $q^{(p-1)/(p+1)}$. Even if $p$ ranges from 2/3 to 3/2, the slope exponent varies only from −0.2 to 0.2. From BCE 0.01 to 0.001 the reference margin grows by a factor of about 1.5, changing this slope by less than 9%. **This explains how different mechanisms can look alike over a finite window.** It does not assume real tasks all have gain costs in this range.

![Strong groups and normalized slopes in the same grouped network on XOR and bit copying](assets/static_volume/sharing_en.png)

*Figure 2. Complete two-bit tables, 128 groups of 128 tanh units. Precision depth is divided by the square root of the number of units. The slope panel uses each task’s own initial value as the reference; strong groups are counted using a prespecified gain threshold.*

In this deliberately constructed network, units in a group share a Gaussian gain $a$ of variance 1/128. The strong-group threshold $|a|>1.04021/2$ comes from a prior calculation. Let $M$ be the total number of units. As $t/\sqrt M$ rises from 0.08 to 0.24, the strong fraction on XOR climbs from 28.6% to 75.8%, but $\kappa/\sqrt M$ moves only from 5.479 to 5.531. At 0.50, almost all groups are strong and the coefficient reaches 5.805. With identical wiring but a bit-copy target, the coefficient already rises from 1.369 to 1.741 in the first window. The strong fraction is an independent observation, not the model's optimal count. [Threshold data](assets/static_volume/groups.csv)

### An ordinary four-bit network: how much can one unit tell us? {#one-unit}

For the 4→16→1 network above, we do not posit a number of strong groups. Gaussian quadrature over four input weights and one bias of a single untrained hidden unit retains its **joint** response to all 16 rows. A feature that helps several rows together is more useful than one that helps one row at another's expense. At BCE 0.004 we estimate the elasticity $\alpha=d\ln\kappa/d\ln t$ with features fixed or allowed to adjust, then integrate $\widehat\kappa(t)=\widehat\kappa(t_0)(t/t_0)^\alpha$ on both sides. No measured whole-network slopes were used to fit unit parameters.

Compare the average slopes over 0.01 to 0.004 and 0.004 to 0.001, using $d=\ln(\bar\kappa_2/\bar\kappa_1)$. This is a **retrospective test** against an earlier 8-pool SMC archive. Of 1,992 representatives, 1,991 have complete records and 998 also have no warnings. The table reports median absolute errors in $d$ across representatives.

| Method | Complete 1,991 | No warnings 998 |
|---|---:|---:|
| Keep hidden features fixed | 0.1990 | 0.2053 |
| Predict a flat slope | 0.0212 | 0.0207 |
| Allow joint adjustment across rows | 0.0042 | 0.0034 |
| Difference between pool halves, for scale | 0.0044 | 0.0034 |

In the warning-free subset the median elasticity drops from 1.104 to 0.092. Even a stronger post hoc baseline, always guessing $d=0.02$, has error 0.0053. Joint response wins on 647 of 998 cases. It helps explain **curvature**, not precise probabilities: a median error of only 1.72% in the average slope still corresponds to a median factor of about 104 in the end-to-end volume ratio. Four-bit parity, flagged in the archive, is a miss: 0.0045 predicted versus about 0.0502 recorded. [Per-rule backtest](assets/static_volume/response.csv)

## Separating representation, headroom and volume {#resources}

Raise the requested margins on half the training rows by 10% and lower the other half by 10%, holding the hidden features fixed. How long a readout do we now need? Reverse the halves, then try other partitions. This tests which demands help or hinder each other without first looking at the volume curve.

Form the readout design matrix $B$ for given hidden features $H$ with each row multiplied by the label sign, including the actual scaling and bias column. For a whitened linear readout $v$ and requested margins $u$, define the following when strict separation is feasible:

$$
W_H(u)=\min_{Bv\ge u}\lVert v\rVert,\qquad
g_H=W_H(\mathbf 1)^{-2},\qquad R_H(u)=\frac{W_H(u)}{W_H(\mathbf 1)} .
$$

- **Representation stability**: after removing overall strength, does the population respond similarly to the same relative demands $R_H$? Specify the interface, probes and tolerance. Here we inspect only the last hidden interface, not the identity of units or the stability of earlier layers.
- **Headroom**: a unit readout budget supports a common margin of $\sqrt{g_H}$. If only the readout can change and its length is capped at $b$, the remaining margin above target $q$ is $b\sqrt{g_H}-q$. A negative value means a shortfall. A fixed total norm leaves less for the readout as the hidden layers use more.
- **Availability under the prior**: even if some configurations achieve large gain, how common are they? That matters for static volume. A high ceiling, ample headroom and high probability are different properties.

We tested 30 relative demands on each of 131 screened four-bit rules. From BCE 0.01 to 0.001, the median ratio of mean squared gains was 1.530. For each rule we averaged the absolute shift in population mean $R_H$ over 30 probes. The median across rules was only 0.790 percentage points. At tolerances of 0.5, 1 and 2 points, 9, 109 and 131 rules qualified. **Similar coordination can support a very different signal strength.** [Per-rule measurements](assets/static_volume/resources.csv)

### Why do some training margins move together? {#margin-gaps}

For a large signed margin $m_i$, BCE on row $i$ is $\ell_i=\ln(1+e^{-m_i})\simeq e^{-m_i}$, so $m_i-m_j\simeq\ln(\ell_j/\ell_i)$. If several rows retain stable shares of the loss while the average falls with the threshold, their margins grow almost in step. This neither requires equal margins on every row nor identifies a unique representation.

For a four-bit table with 1111 as its only exception, that row and its four nearest neighbors account for 98.35% of loss initially and 99.68% later. Their mean margins increase by 2.24 to 2.36, close to $\ln 10$, while the easy row 0000 gains 5.07. With partial labels, unseen rows are absent from the loss. Their signs or margins can still change as candidate implementations gain or lose share. [Margins and loss shares on all 16 rows](assets/static_volume/margins.csv)

### Can changing headroom alone reverse the curvature? {#reserve-test}

Fix four-bit AND, hidden width 16 and a sphere with RMS whitened coordinate 10. For each implementation hold the hidden features and readout length fixed. Let $T_*$ be the greatest precision depth attainable by rotating the readout. Split initial headroom $T_*-t$ into ten bins. Reweight two adjacent bins for a narrow group or the lowest and highest for a two-tail group. Match initial slopes in calibration and use the same weights on independent samples. Entries are mean slopes from BCE 0.01 to 0.003162 minus each group's measured initial slope.

| Hidden layers | Narrow | Original | Two tails |
|---:|---:|---:|---:|
| 1 | +0.221 | +0.022 | −0.285 |
| 2 | +0.089 | −0.010 | −0.176 |
| 3 | +0.063 | −0.015 | −0.132 |

The narrow group approaches its limit together. In the two-tail group, solutions with little headroom rapidly lose share to those with more. Similar starts can therefore lead to steepening or flattening. The ordering also holds on the sphere with RMS 12.5. These are reweighted populations, not three outcomes under an unchanged measure. [Independent validation](assets/static_volume/reserves.csv)

## Change two labels: which way does a 1D CNN bend? {#cnn-window}

Place four binary digits on a ring. One task asks if two ones are adjacent; the other asks if there are at least two ones. Only 0101 and 1010 change labels among the 16 inputs. The network has 16 circular filters of width 3, tanh, global average pooling and a linear readout, with 81 independent standard Gaussian coordinates. The two affine maps including biases are divided by $\sqrt 3$ and 4.

First integrate over the four parameters of **one shared filter**, combining responses according to the frequency of three-bit windows in each row. Treating the four positions as independent filters would erase the sharing. We estimated elasticity only at BCE 0.004 and recorded forecasts before measuring the full network. Increases below are ratios of local slopes at 0.001 and 0.01 minus 1.

| Quantity | Adjacent | Count |
|---|---:|---:|
| Forecast holding feature response fixed | +55.06% | +55.38% |
| Forecast allowing filters to adjust | +8.39% | +12.58% |
| Local integration | +8.76% | +12.95% |
| Independent SMC, second-half / first-half mean slope | 1.0422 | 1.0638 |
| Mean minimum squared readout length with early filters / measured late mean | 1.367 | 1.318 |

![Local slopes at nine thresholds and predicted versus measured increases for adjacency and counting](assets/static_volume/cnn_en.png)

*Figure 3. Across a tenfold change in BCE the left panel retains absolute slopes. The right compares relative endpoint changes. Adjacency costs more per step, yet its cost grows more slowly.*

Under the prespecified criterion $\ln(\max\kappa/\min\kappa)\le0.10$ over 9 points, adjacency qualifies and counting narrowly misses. This does not mark two different phases. A retrospective decomposition along a fixed training demand gives hidden signal and readout factors of 1.181 and 1.298 for adjacency, 1.167 and 1.335 for counting. **Their product is the common amplitude by definition; the individual growth factors are observations.** The frozen-filter test allows the entire readout to change and requires only mean BCE. Early features can work but need a larger readout budget. [Forecasts and components](assets/static_volume/cnn.csv) · [Nine local measurements](assets/static_volume/cnn_steps.csv) · [Independent volumes](assets/static_volume/cnn_integral.csv)

### A straight-looking curve can hide a changing slope {#stress}

Using the same window and log tolerance on a separate archive of mixed three- and four-bit architectures under a Gaussian prior, 259 of 278 combinations passed numerical screening. Comparing half-window averages, 186 qualified as stable. Comparing endpoints, 83 qualified. Requiring the maximum and minimum across 6 nodes to pass left 74. This is a deliberately selected stress test, not a prevalence estimate for deployed networks. [All cases including failed screens](assets/static_volume/stress.csv)

In the same archive, 195 combinations passed under a Gaussian and all three spherical budgets. Compare only these 195 cases using the same endpoint tolerance. The reference per case is an **upper bound** on the minimum whitened half squared norm found at the last threshold. Each sphere fixes a multiple of that energy, not a common absolute radius across tasks.

| Measure or budget | Decreasing | Stable | Increasing |
|---|---:|---:|---:|
| Gaussian | 94 | 73 | 28 |
| Sphere 1.15 times | 0 | 0 | 195 |
| Sphere 2 times | 7 | 60 | 128 |
| Sphere 5 times | 49 | 107 | 39 |

Tight budgets place more solutions near the feasibility boundary. Looser ones recover plateaus but also many declining slopes. A Gaussian allows the relative masses at different radii to change with the threshold and cannot be identified with a single sphere.

Consider two orthogonal inputs and an RMS-normalized network of width 512. With fixed gain, a line fitted to negative log volume under a Gaussian prior reaches $R^2$ of 0.9978, yet the local slope grows to 1.413 times its starting value. Adding one adjustable shared gain changes this ratio to 0.963. On a fixed norm sphere the ratios are 1.455 and 0.967 respectively. One more scale that can coordinate with the readout is enough to change the direction of curvature here. [Normalization integrals](assets/static_volume/normalization.csv)

## Why do slopes vary so much across rules? {#directions}

Consider the [effective-parameter hypothesis](update-geometry.html#effective-directions). If one adjustment helps many rows, there is an opportunity for reuse. Its economy depends both on how many combinations of parameters are constrained and on how fast their costs rise.

In a separate full-table study of the same 4→16→1 network, whiten the parameters to standard Gaussian prior coordinates $z$. Among passing networks, the uncentered second moment $\mathbb E[zz^\top]$ has eigenvalues $r_i>0$. For a zero-mean Gaussian matching this moment, the cost captured in each direction is $c_i=(r_i-1-\ln r_i)/(2\ln 2)$ bits. We describe the number of directions and their cost by a participation ratio and a mean intensity:

$$
K_2=\sum_i c_i,\qquad n_{\rm eff}=\frac{K_2^2}{\sum_i c_i^2},\qquad u=\frac{K_2}{n_{\rm eff}} .
$$

| Full rule | Mean participation | Cost growth per direction | Volume slope |
|---|---:|---:|---:|
| Copy first bit | 17.9 | 1.35 | 25.57 |
| AND2 | 17.4 | 2.29 | 41.97 |
| XOR2 | 39.9 | 1.93 | 84.42 |

The interval is 0.01 to 0.001. The second column averages the two endpoint participation ratios. The third divides the change in $u$ by $\log_2 10$. The last is calculated separately from total volume. Copy and AND involve similar counts but differ in cost growth. XOR has lower per-direction growth than AND but involves many more directions. [Endpoints for six rules](assets/static_volume/directions.csv)

Participation is neither a minimum parameter count nor a tally of reuse. Total cost includes departures from the matching Gaussian, and $n_{\rm eff}$ itself can change. **Multiplying the two columns does not give the Neural K slope.** The diagnostic refines the hypothesis without replacing volume measurement.

## Computing Neural K from internal representations {#representation-cost}

The volume slope for XOR2 in the table above is 84.42. Can we predict it from representations before looking at the full network's volume curve? Two questions matter here. How many bits does it cost to implement the rule at a given threshold? How many more bits will the next tightening cost?

### Exact decomposition: what do features and readout cost? {#kl-split}

Fix a complete rule and a threshold with passing mass $V>0$. Write $R$ for the matrix of backbone features on all constrained inputs. Let $P_R$ denote its prior distribution, $Q_R$ its distribution among passing networks, and $v(r)=\Pr(L_D\le\epsilon\mid R=r)$. The [conditional distribution above](#selection) gives $dQ_R/dP_R=v/V$. Taking base-2 logarithms and averaging over passing networks yields

$$
\boxed{K=D_{\mathrm{KL},2}(Q_R\Vert P_R)
+\mathbb E_{r\sim Q_R}[-\log_2 v(r)]}.
$$

**The first term is the cost of selecting representations.** It grows when passing networks concentrate on features rare under the prior. **The second is the remaining cost given the representation.** If all effects of the backbone on the loss pass through $R$ and the readout is drawn independently, this is the average cost of reading out the target. Take the negative logarithm for each representation before averaging.

The identity requires neither a Gaussian measure nor a particular wiring diagram. For a coarse statistic of the features, the remaining cost includes details that the statistic omits. The split depends on the level of description; the sum does not. Estimating the distributions can still be difficult.

We can evaluate both terms in the [two-point model](#two-points). Set $R=a$, integrate the readout probability at each distinguishing strength, then compute both costs under the passing population. As before, $s=0.07$ and $A=1$. All costs are in bits.

| Mean BCE limit | Feature selection | Readout | Total K |
|---|---:|---:|---:|
| 0.01 | 48.243 | 52.601 | 100.844 |
| 0.001 | 72.162 | 76.344 | 148.507 |
| 10⁻⁸ | 147.847 | 253.475 | 401.322 |
| 10⁻¹⁰ | 149.912 | 390.559 | 540.471 |

On the plateau, tightening from 0.01 to 0.001 adds 23.92 and 23.74 bits respectively. Near the feature cap, from 10⁻⁸ to 10⁻¹⁰, **the readout accounts for about 98.5% of the additional cost**. This describes two intervals in this model, not a law of equal costs across layers.

### Route one: estimate the curve from hidden geometry {#readout-geometry}

For an independent standard Gaussian readout, absorb the actual scales and bias column into each feature row $a_i$, with labels $y_i=\pm1$. For a given backbone, how much signed margin can a unit readout budget guarantee on the worst row?

$$
m(R)=\max_{\lVert w\rVert\le1}\min_i y_i a_i^\top w,\qquad
\widehat K(t)=-\log_2\mathbb E_{P_R}
\left[\exp\left(-\frac{t^2}{2m(R)^2}\right)\right].
$$

Approximating the required margin at low loss by $t$, the shortest readout has length $t/m(R)$. The expression uses its Gaussian energy to approximate the passing probability, with zero contribution for inseparable features. It omits the volume around good directions and differences in how rows share the BCE budget. We integrate over the **backbone prior** by SMC without drawing readouts to test the full BCE event or fitting architecture-specific corrections.

We tested eight backbones of hidden width 16 on seven common tasks with complete three-bit tables. We recorded geometric predictions before comparing them with full-network SMC. The table scores **interval slopes** from BCE 0.01 to 0.001. The prespecified criteria were mean absolute relative error below 5%, maximum error at most 10%, and Spearman rank correlation of at least 0.90.

| Backbone | Mean error | Max error | Rank correlation | Result |
|---|---:|---:|---:|---|
| One hidden layer, tanh | 1.72% | 5.27% | 1.000 | Pass |
| One hidden layer, ReLU | 9.37% | 53.36% | 1.000 | Fail |
| Two hidden layers, ReLU | 2.91% | 6.35% | 1.000 | Pass |
| Two hidden layers, Leaky ReLU | 3.87% | 10.56% | 1.000 | Fail |
| Three hidden layers, tanh, independent | 0.57% | 0.83% | 1.000 | Pass |
| Three hidden layers, tanh, last two tied | 0.57% | 1.26% | 1.000 | Pass |
| Two circular convolutions, tanh, flat readout | 0.49% | 0.79% | 1.000 | Pass |
| Three-step tanh RNN, final state | 2.91% | 8.55% | 0.964 | Pass |

**Six passed. Accurate ranks need not mean accurate values.** The single-hidden-layer ReLU network ranked all seven rules correctly, yet its predicted slope for three-bit parity was 160.93 against 104.94 measured. All 56 cases were retained, including 8 numerical warnings. The median absolute error in K at 0.001 was still 5.05 bits. [Both endpoints by task, including warning flags](assets/static_volume/geometry.csv)

### Route two: forecast an increment from one threshold {#slope-forecast}

This time we use full-network particles passing a BCE threshold of 0.01, without looking at later thresholds. For each particle, fix its backbone and whitened readout direction, varying only the readout length. On the complete four-bit table, $16\epsilon<\ln 2$ guarantees correct signs on every row. Increasing the length along such a ray decreases BCE monotonically. Once we find the minimum passing length, the Gaussian radius tail gives the ray's local slope and its rate of change.

Compute population curvature as the [fixed term minus reselection](#curvature). A first-order expansion of the slope then predicts the interval average and the cost increment:

$$
\widehat{\bar\kappa}=\kappa(t_0)+\frac{\Delta t}{2}\kappa'(t_0),
\qquad \widehat{\Delta K}=\widehat{\bar\kappa}\frac{\Delta t}{\ln 2}.
$$

From 0.01 to 0.001, $\Delta t=\ln 10$. One batch provided the forecasts; two independently sampled batches measured interval slopes. The table reports median absolute relative errors on the same 18 four-bit rules.

| Information used for prediction | 4→16→1 tanh | 4→16→16→1 tanh |
|---|---:|---:|
| Reuse the slope from 0.04 to 0.01 | 2.89% | 9.71% |
| Local slope at 0.01 alone | 2.21% | 4.70% |
| Slope and curvature at 0.01 | **1.08%** | **2.10%** |

Return to XOR2 with one hidden layer. The initial local slope was 82.18. The fixed-ray term was 19.56 and the reselection term 17.90. Using the unrounded values gives a predicted interval slope of **84.09** against **84.42** measured. The predicted increment was **279.33 bits**, compared with **280.44 bits** measured. [Components and independent endpoints for 36 cases](assets/static_volume/forecast.csv)

This route uses the coordination of features and readout, not just a mean hidden feature matrix. A single threshold can tell us about nearby increments. Recovering absolute K at the endpoint still requires the starting cost, and a local expansion may fail across a plateau boundary.

### Five bits: can the starting point predict the bend? {#five-bit}

This time no later slopes enter the forecast. We crossed 11 small architectures, including multilayer, residual, recurrent, convolutional and normalized networks, with 7 tasks. Given all 32 labels we measured hidden features at BCE 0.01, recorded forecasts, then measured whole networks down to 0.001 with independent random streams. The readout is linear, independent and Gaussian.

For each hidden table find the shortest whitened readout that passes at the starting threshold. Let $R$ be half its squared length. Multiply the hidden prior by $e^{-R}$ and renormalize, giving zero weight to inseparable tables. Compute two quantities in this population:

$$
D_R=\frac{2\operatorname{Var}(R)}{\mathbb E R},\qquad
u=\mathbb E\left[\frac{\sum_i m_i\sigma(-m_i)}{\sum_i\ell_i}\right].
$$

Here $m_i$ is the signed margin of the shortest readout on training row i, and $\sigma$ denotes the sigmoid. **The first quantity measures the opportunity to save on readout energy across hidden tables. The second measures how fast training loss falls as a given readout scales up.** This is where the [allocation of loss across training rows](#margin-gaps) enters the forecast.

Scale readout length by $s$. The approximate cost is $-\ln\mathbb E_{\rm prior}\exp(-s^2R)$. Its slope with respect to $s$ is $2s$ times mean energy under the new weights. The log elasticity of this slope at $s=1$ is exactly $1-D_R$. Direct scaling contributes 1; reselecting among hidden tables subtracts $D_R$. Extrapolating this elasticity and using $s\simeq1+\ln(10)/u$ for the required scaling gives

$$
\frac{\widehat\kappa_1}{\widehat\kappa_0}
\simeq\left(1+\frac{\ln 10}{u}\right)^{1-D_R}.
$$

**What needs to be close to 1?** If the initial $D_R$ is near 1, reselection roughly offsets the rising cost of a stronger readout. A substantially smaller or larger value predicts steepening or flattening. This does not define stability from an observed flat curve. It approximates directional volume by minimum energy and carries a local relation forward. Sampling at the starting point is still necessary.

| Complete five-bit tables | Cases | Median relative error of endpoint ratio | Direction correct on clear changes | Correct decrease, stable or increase |
|---|---:|---:|---:|---:|
| All first runs, including warnings | 77 | 1.79% | 52 / 52 | 74 / 77 |
| Both hidden and full measurements passed | 59 | 1.48% | 37 / 37 | 57 / 59 |

Absolute natural log endpoint ratio at most 0.10 counts as stable. The screened observations comprise 33 decreases, 22 stable cases and 4 increases. The misses are single-exception with two tanh layers and constant with two ReLU layers. Always predicting no change gives median error 16.26%. A rejected five-bit parity case with gain normalization even had a chain with zero acceptance. **Predicting departures from a plateau does not imply that plateaus are universal.** [All 77 forecasts, measurements and screens](assets/static_volume/five.csv)

## Pressure balance: what is independent of the wiring? {#pressure}

Pressure here measures a local response, not computation performed. The author helped guide this line of inquiry. See the [contributions and review note](#derivations) for the scope of the derivations.

### A comparison that needs no derivatives {#finite}

Replace a branch with a skip connection, or tie two previously independent matrices. Even if the parameter count changes, we can compare passing probabilities at two thresholds for the same task and loss scale, given a reference probability measure for each network. Let $R(t)=\ln[V_1(t)/V_0(t)]$ denote the log-volume gain from this change. When all four masses are positive, the interval slopes satisfy the exact identity

$$
\bar\kappa_1-\bar\kappa_0
=-\frac{R(t_2)-R(t_1)}{t_2-t_1},\qquad t_2>t_1.
$$

For example, a change that doubles passing mass at both thresholds leaves the interval slope unchanged. The slope falls only when the **relative benefit grows at the tighter threshold**. This requires neither regular wiring nor differentiability, but we still need to measure the gain. The diagram alone does not tell us its sign.

### A common measure of success {#response}

Treat a network as a set of components that can be perturbed separately. For example, scale the prior standard deviation of one parameter block and measure whether the entire network is more or less likely to pass. For scale $s_i$ define signed pressure $\Pi_i$. Where $\ln V$ is twice continuously differentiable,

$$
\Pi_i=\frac{\partial\ln V}{\partial\ln s_i},\qquad
\frac{\partial\Pi_i}{\partial\ln s_j}
=\frac{\partial\Pi_j}{\partial\ln s_i},\qquad
\frac{\partial\kappa}{\partial\ln s_i}=-\frac{\partial\Pi_i}{\partial t}.
$$

The first cross relation says a change in one component can affect the marginal benefit of another, with equal local responses in both directions. The second connects pressure balance to Neural K: **if scaling a module up helps more at tighter thresholds, scaling it up reduces the local contraction slope.** If the benefit is identical at every threshold, only the level of the log-volume curve changes.

These relations come from a single scalar, $\ln V$. They do not require a chain, a feedforward network, or equal pressures. For independent Gaussian blocks, set $S_i=\lVert\theta_i/s_i\rVert^2-d_i$, where $d_i$ counts independent parameters. If the event does not depend explicitly on the scales, $\Pi_i=\mathbb E[S_i\mid L_D\le\epsilon]$, and the cross response of distinct blocks is the covariance of their scores in the passing population. **A weight used three times is still drawn only once.** On a fixed norm sphere independent block scaling may not be available; admissible interventions must be specified afresh.

### Same graph, different training labels {#fork}

In a fork, the short branch A sees only the first bit, while B sees both bits. We add their readouts and require mean BCE at most 0.04 on all four bipolar inputs. With 1.5 tanh, we increased only the readout standard deviation of A by 25%. Passing mass rose **14.7%** for copying the first bit but fell **20.1%** for copying the second. A cannot distinguish values of the second bit; amplifying its random output burdens the other branch.

![The branch effect changes sign with the task; predictions and measurements on four computation graphs](assets/static_volume/graphs_en.png)

*Figure 4. Left: only the short branch scale changes. Right: each point is one intervention. The dashed line is agreement between the first-order forecast and measurement on a fresh sample. The orange point has the wrong predicted sign for the change in volume.*

We tested a fork, a skip connection, a repeated matrix and an elementwise product, with two activations, five label types and two interventions (increase A by 25% or W by 12%). We made predictions from each baseline sample before testing on fresh draws. First-order predictions got the signs right in **79/80** cases each for the volume change and the change in B pressure, with different misses. These 80 comparisons share graphs and tasks; they are not independent discoveries. [Interventions and errors](assets/static_volume/interventions.csv)

A separate two-way perturbation of the fork gives a numerical check. For the first bit, the covariance forecast was −0.346, changing A and measuring B gave −0.341, and the reverse gave −0.345. For the second bit the values were +0.732, +0.723 and +0.715. The symmetry concerns statistical responses, not neural signals traveling backwards. [Reciprocal checks with standard errors](assets/static_volume/reciprocal.csv)

### Which equations depend on the wiring? {#loop}

Use the same matrix W three times. A reads after its first use, B after its third. For a bias-free repeated block with a positively homogeneous activation of degree one, multiplying W by $c$ scales the signals by $c$ and $c^3$. Dividing each readout by the corresponding factor preserves every output. If the complete loss is also preserved, differentiation gives

$$
\Pi_W=\Pi_A+3\Pi_B.
$$

| Loop copying the first bit | Homogeneous formula | Measured W pressure | With activation correction |
|---|---:|---:|---:|
| Leaky ReLU | 1.882 | 1.874 | 1.882 |
| 1.5 tanh | 1.056 | 0.432 | 0.433 |

The tanh activation is not homogeneous. At call $j$, let $\delta_j$ denote the difference between scale pressures measured just before and just after the activation. This graph needs the extra term $\delta_1+2\delta_2+3\delta_3$. The correction uses internal responses. It checks the balance relation rather than predicting the result from wiring alone. [Balance terms by graph](assets/static_volume/balance.csv)

Auxiliary losses offer another constraint independent of wiring. If $L=\sum_j c_j L_j$ with positive coefficients and a reference measure independent of them, define $\rho_j=\partial(-\ln V)/\partial\ln c_j$. Wherever differentiable, $\sum_j\rho_j=\kappa$: scaling all coefficients together is equivalent to tightening the threshold. This apportions **loss requirements**, not the pressures of the parameter blocks.

**The common principle is a comparison of probabilities, with conditional constraints rather than fixed shares of a flow.** Auxiliary losses or direct weight penalties require rechecking invariance of the full loss. For discrete switches, nonsmooth points or zero passing mass, finite probability comparisons may still be possible when logarithmic derivatives are not. Pressure does not measure operations, and reciprocity does not imply an exponential plateau.

### Can pressure balance predict the split? {#cost-shares}

Write the [KL decomposition](#kl-split) in natural logs as $F=A+B$. Here $A$ pays for reselecting the backbone and $B=\mathbb E_{Q_t}[-\ln v_H(t)]$ is the conditional readout cost. When the threshold tightens, the readout's incremental share is $\Delta B/\Delta F$. This is neither its share of parameters nor its share of amplitude growth in the convolutional example.

We crossed 7 three-bit graphs with 7 tasks, excluding one full-parity combination impossible by construction. The other 48 used 16 modules each. A single untrained module's joint response to training rows predicted local slopes and incremental readout shares, checked against conditioned whole networks. Prior integration passed numerical checks in 38 cases and measurement in 42. **Both passed in 35 cases**. Only this intersection contributes below.

| Comparison | Median error |
|---|---:|
| Local slopes at BCE 0.01, 0.004 and 0.001, absolute relative error | 0.745% |
| Incremental readout share from 0.01 to 0.001, absolute error | 0.517 percentage points |
| Always predicting an equal split | 14.15 percentage points |

Balance constrains **the small change that can be exchanged**, not total costs across layers. The equal split at the interior optimum of the additive model follows from its particular costs. It is not an assumption of pressure balance. The other 13 combinations do not enter the errors or count as successful predictions. [Screens and shares](assets/static_volume/sharing.csv) · [Local slopes](assets/static_volume/sharing_nodes.csv)

Tightening the budget also changes the split. For 14 tables we sampled a Gaussian, a fixed total norm and fixed norms per layer. We measured the secant slope of $\ln\kappa$ near a common center, multiplied by central $t$. Both constraints raised this quantity on all 13 tables passing the paired screens. With the predicted increase as denominator, as in the original test, median absolute relative errors of 1.35% and 2.41%, respectively. Four-bit parity failed screening. Fixing **conditional mean** energy and placing every solution on a sphere are distinct constraints. This tests an approximation for the latter. [Three budgets](assets/static_volume/budgets.csv) · [Why radius and width differ](width-double-descent.html#width-concentration)

### Can one arrangement help every difficult row? {#shared-feasibility}

Pressure balance faces a feasibility constraint. Assign an importance weight to each row and then choose the most helpful wiring. A new list of weights lets us choose different wiring. A single network, however, faces all training rows at once. **An improvement for every list of priorities need not give one arrangement that improves every row.**

Consider five independent, equally likely signs $x,z,u,v,s$, with label $x$. The main branch reads $x+0.8z$. A positive main coefficient gets every sign right, but examples with $xz=-1$ get only a fifth of that coefficient as signed margin. Four auxiliary branches see the interference and switches, not $x$. For $s=1$ the switches are $(1,u,v,uv)$; otherwise they are $(-1,1,1,1)$. Each multiplies $z$ with a coefficient of either sign.

Divide each row equally among $n$ groups. The first auxiliary can select just one group, amplify it by $\sqrt n$ and supply zero elsewhere. Orient the signs to correct the original hard rows and give the four coefficients a total absolute budget of at most 1. In an uncovered group at $s=1$, the last three contributions average to zero over $u,v$. The worst row can improve by at most zero. Setting all four coefficients to zero attains this bound. Conversely, set the coefficients in the proportions $(2\sqrt n,1,1,1)$. Averaging the outputs of all group choices first gives every row at least $1/(3+2\sqrt n)$ of improvement. For any fixed priorities at least one choice must attain that weighted average. At $n=16$ the answers are 0 and at least $1/11$. Allowing simultaneous use of all specialist outputs changes what is feasible. It is an extra operation. [Row-level optimization](assets/static_volume/coverage.csv)

**What does arithmetic tensor geometry add?** Replace the interference by $zH$, where $H_{ijkl}=U_{ik}V_{jl}$ and each sign matrix has orthogonal rows. Only the first auxiliary has to reconstruct this table. Suppose it can only add products of two crossed pairings: one bank reads $(i,j)$ and $(k,l)$, the other reads $(i,l)$ and $(j,k)$. Each bank has at most $d$ terms and each field has $d$ values. The two banks may cancel arbitrarily. Bounding each one's correlation with $H$ separately does not control the direction left after cancellation.

Let $X$ be the combined signal. Orient it for correction and form the elementwise product $HX$. Denote its minimum and maximum entries by $m,M$. Write $b>0$ for the first strength and $S$ for the sum of the other three correction coefficients. Average the three groups with two negative signs among the last three switches at $s=1$, then consider $s=-1$. Improving all hard rows by $\delta>0$ requires

$$
bm-S/3\ge\delta,\qquad S-bM\ge\delta .
$$

Thus $M<3m$: even the strongest help cannot overshoot by too much. Write $e=HX$. Averaging $(e-m)(M-e)\ge0$ yields the squared cosine bound $\rho^2=(\mathbb E e)^2/\mathbb E e^2\ge4mM/(m+M)^2>3/4$. This part follows from the sample requirements.

In the other direction, using [Feng's four-point placement in Section 14.4](https://arxiv.org/html/2612.21913v1#S14.SS4) and the OpenAI preprint's [real correlation bound](https://github.com/openai/math/blob/main/preprints/Arithmetic-tensor-geometry-December-11-2026/build/main.tex#L2205), [sum bound](https://github.com/openai/math/blob/main/preprints/Arithmetic-tensor-geometry-December-11-2026/build/main.tex#L633) and [planar condition](https://github.com/openai/math/blob/main/preprints/Arithmetic-tensor-geometry-December-11-2026/build/main.tex#L5129), our conditional bound for this wiring is $\rho^2\le 2d^{-\gamma}$, where $\gamma=\sqrt 2-(1+\sqrt 3)/2$. Among powers of 2, $d=2^{30}$ is the first size where the bound is below $3/4$. This rules out simultaneous relief on all original hard rows under these assumptions, not a gain on some rows or a reduction in mean loss at finite precision. A different final operation can invalidate the bound. This is a sufficient condition, not a measured threshold. The small networks below do not depend on that external theorem. [Derivation and review status](#derivations)

### Equally feasible, but when does an arrangement become common? {#coordination}

Return to two values per field and a sign matrix with rows $(1,1)$ and $(1,-1)$. Each of the two crossed computations inside the first auxiliary uses two adjustable real matrices of order two. The four tables can be independent, shared within one bank, shared within each bank separately, or shared across banks with a column swap and sign flip in the second bank. Each independent table is uniform on the sphere of radius $\sqrt 2$. The five outer coefficients are each the dot product of two independent standard Gaussian vectors in two dimensions. The four auxiliaries have an additional gain of 2. Use mean BCE over all 512 equally weighted rows and write $t=-\ln\epsilon$ and $F=-\ln V$ for precision and cost.

Writing $W$ for the sign matrix, the two paths in the first auxiliary sum to $A_{ij}(W^\top A'W)_{kl}+(BW)_{il}(W^\top B')_{kj}$. The four choices below are no sharing, $A'=A$ alone, additionally $B'=B$, or instead $B=AE,\ B'=A'E$, where $E$ exchanges the columns and negates one. The direct-reuse control sets $B=A,\ B'=A'$.

All four designs can provide the ideal correction, with the same predicted leading term $(25/7)t$ at low loss. The number of directions that must line up differs. Near the ideal solution, perturbations that change the correction at first order must shrink roughly as $1/t$. Paired motions that cancel at first order need only shrink as $1/\sqrt t$. With $r,s$ directions of the two kinds, this local model adds about $(r+s/2)\ln t$ to the cost of coordination. The extra cost can delay adoption without changing the limiting slope.

Record the first crossing of one half by the fraction of qualifying networks with a strong first correction, $2|B_1|>2$. The forecast needs the volume prefactors of both strong and weak groups, not just direction counts. These are static populations at different thresholds, not training times.

| Wiring | First- and second-order directions | Predicted log coefficient | Forecast t | Integrated crossing bracket |
|---|---:|---:|---:|---:|
| Independent tables (retrospective) | 9, 2 | 10 | 24.99 | 25.5 to 26 |
| Sharing within one bank | 8, 0 | 8 | 19.82 | 19.5 to 20 |
| Sharing within each bank | 5, 0 | 5 | 10.91 | 10.5 to 11 |
| Complementary reuse across banks | 3, 2 | 4 | 6.13 | 6 to 6.25 |

![Strong correction shares, forecasts and crossing brackets for four wirings](assets/static_volume/coordination_en.png)

The first row was already known and is not a prospective success. We recorded each of the other three forecasts before measuring the corresponding full curve. Changing the strength criterion moves the crossing. [Forecasts and interpolation](assets/static_volume/coordination.csv) · [Shares by threshold](assets/static_volume/adoption.csv)

**Sample frequencies can reverse the preference.** Compare only direct and complementary reuse on the second call. With 16 equally frequent addresses the complementary design never increases loss at matched parameters. After orienting the correction it averages away the variation introduced by two other fields, and BCE is convex. If the four corners $i=j,k=l$ dominate and the remaining 12 addresses together have frequency $3/65536$, direct reuse can concentrate the correction at those corners. Fix this distribution. At threshold 0.001 direct reuse has 4.35 times the qualifying volume of complementary reuse. At $t=12$ complementary reuse leads by a factor of 44.61. The rare addresses have the same frequency but the budget for errors on them has shrunk. [Frequency control](assets/static_volume/mixing.csv) · [Switches and cycles](static-features.html#complements)

### Why can the same 20 parameters give different powers at the boundary? {#edge-cost}

Return to the five-bit task without groups or inner tables. P retains the original switches. Only at $s=1$ does Q replace $uv$ by $-uv$. Each of the five branches still has four real parameters. Now use a **uniform sphere at fixed total norm** with budget $S=\|\theta\|^2/2$ and mean BCE threshold 0.001. At auxiliary gain 2, P and Q need minimum budgets of about 21.87 and 29.66 respectively.

Let $b$ denote the four auxiliary coefficients, $a(b)$ the minimum qualifying main coefficient at fixed auxiliaries and $C(b)=a(b)+\|b\|_1$. Change orthogonally to sums and differences of each pair of vectors. Integrating out the main coefficient and the freedom that leaves the dot products unchanged gives

$$
V(S)=\frac{9!}{32\cdot 5!\,S^9}\int [S-C(b)]_+^5\,d^4 b .
$$

When the budget exceeds the minimum by only $\delta$, how much room do the four auxiliary directions need beyond that fifth power? At gain 2, departures near the minimum can compensate to first order. Each can move about $\sqrt\delta$, giving a predicted power of $5+4/2=7$. At gain 0.2 the cheapest arrangement uses no auxiliaries, but keeping them out of the way confines each to order $\delta$. The power is then 9. Right at activation, three directions permit first-order compensation on one side. The prediction is 7.5.

Take the base-2 logarithm of the ratio of $VS^9$ at adjacent doubled reserves. For P and Q the results are 7.002 and 7.002; 9.000 and 9.000; 7.501 and 7.500, respectively. These are **powers of the remaining budget near feasibility**, not exponential slopes under a Gaussian measure. Counting unused neurons cannot explain them. [Reserves and independent integrals](assets/static_volume/edge_powers.csv)

## Do changing slopes also change the ranking? {#ordering}

**An initially rare solution can overtake another without the slopes ever swapping order.** Starting volumes differ. If the smaller one contracts more slowly, the cumulative advantage can erase the gap. Conversely, a temporary reversal in slope need not change the volume winner.

For complete four-bit tables, separate the early window of 0.04 to 0.01 from the late window of 0.004 to 0.001. Neither permits a wrong sign. Each equivalence class counts once. We compare average slopes, defining the early relative gap using the smaller slope as denominator.

| Record | Classes | Spearman | Pairs in same order | Reversals with early gap at least 5% |
|---|---:|---:|---:|---:|
| Original 8 pools | 1,991 | 0.99465 | 97.20% | 1,181 / 1,619,925 |
| Independent 4-pool repeat | 1,992 | 0.99135 | 96.36% | 3,276 / 1,640,158 |

Next, take any 12 of the 16 rows and any labels on them. Compare the 16 compatible **complete tables** for each setting. The slowest-contracting class stayed the same in 92.93% and 90.01% of settings respectively, or 99.969% and 99.870% with a lead of at least 5% over the next distinct class. Settings overlap heavily and are not independent replicates. Each full table constrains the remaining 4 rows too. **These are not conditional votes after training on just 12 rows.** Sampling variability can also reorder close neighbors. [Ranking variants](assets/static_volume/order.csv) · [Completion groups](assets/static_volume/completions.csv) · [Core theory](theory-core.html#order-stability)

## Can static volume predict weight norms when SGD reaches the target? {#sgd-norm}

**Ranking and magnitude are different tests.** At the same loss, why does learning four-bit parity often require larger weights than copying one bit? Across 22 held-out rule classes the unit Gaussian ranked radii much like SGD (Spearman **0.948**), yet underestimated the radius in every class.

### Why calibrate the Gaussian if we know the initialization? {#norm-prior}

**The Gaussian is a starting point, not a unique measure implied by Neural K.** Following Valle-Pérez, Mingard and colleagues, we study function preferences induced by a parameter prior. We take random initialization as our reference, using independent zero-mean Gaussians with fan-in scaling for the weights. Specific scales and bias conventions vary across experiments. [Valle-Pérez et al. (2019, Appendix C)](https://arxiv.org/pdf/1805.08522#page=17) noted that the shape of the passing region also affects trained weight variance, so it cannot simply be read off as the best prior variance. [Mingard et al. (2021, Appendix A.1)](https://www.jmlr.org/papers/volume22/20-676/20-676.pdf#page=36) also distinguished actual initialization from the reference prior used to compute function probabilities.

In these 4→16→1 tanh experiments, both weights and biases use the inverse square root of the layer's input count. The raw standard deviations are $1/\sqrt{4}=1/2$ and $1/\sqrt{16}=1/4$. Writing $h,o$ for the raw layer parameters, the baseline is a unit Gaussian in the fixed coordinates $z=(2h,4o)$. We always measure the radius $R=\|z\|_2$ in these coordinates.

**The same starting distribution can lead to two different selections.** Static sampling retains prior draws that already pass. SGD moves each initialization along a training path and records where it first enters the passing region. The resulting distributions within the region can differ. When several measures give similar rankings, rank alone tells us little about which measure better describes training. Computing Neural K under a given measure requires no fitting. Here calibration tests whether a common scale learned from some rules improves predictions of **absolute norms on other rules**.

**From spheres to a Gaussian.** Use all 16 binary inputs encoded as 0/1 and labels from rule $f$. On a uniform sphere of radius $r$, the fraction of directions with mean BCE at most $\epsilon$ is $2^{-K_f(r;\epsilon)}$. For $z\sim N(0,\sigma^2 I_{97})$ the conditional radial density is

$$
p_\sigma(r\mid L_f\le\epsilon)\ \propto\
r^{96}\exp\!\left(-\frac{r^2}{2\sigma^2}\right)\,2^{-K_f(r;\epsilon)}.
$$

Two rules share the same radial prior. **What matters is whether the extra cost of the harder rule falls with radius.** A constant cost gap cancels on normalization and gives identical radius distributions. With common support, a decreasing gap favors larger radii for the harder rule among passing networks. At BCE 0.01 the extra cost of four-bit parity over copying one bit fell from 98.96 to 35.86 bits as the radius rose from 48 to 96. Four sampled radii do not establish monotonicity everywhere. This is a cost gap at fixed precision, not the [slope gap in the double-descent study](width-double-descent.html#width-concentration). [Sphere measurements](assets/static_volume/norm_spheres.csv)

![Left: extra cost of parity over copying at fixed precision. Right: static versus first-crossing SGD radii for 22 classes. The dashed line denotes equality.](assets/static_volume/norms_en.png)

### Why can the rank be right but the radius too small? {#norm-calibration}

The left panel motivates the prediction. The right panel uses the conditional RMS radius $\sqrt{\mathbb E_\sigma[R^2\mid L_f\le\epsilon]}$ estimated directly by SMC with a free radius, not interpolation of those four points. The comparison is with the RMS radius when SGD **first** crosses the same mean BCE threshold, not its infinite-time limit or the outcome of one run. SGD updates the raw coordinates at learning rate 0.1 with batches of 8, no momentum and no weight decay.

Input permutations and global label inversion group 54 rules into 33 classes. We used 11 classes at BCE 0.04 with even-numbered seeds to fit two separate one-parameter models: a common Gaussian scale and a multiplier on predictions. We froze both and tested the other 22 classes at BCE 0.01 with 16 odd-numbered seeds per rule. We took the RMS within each class and weighted classes equally. We had seen the historical panel, so this is an exploratory holdout. [Calibration](assets/static_volume/norm_calibration.csv) · [Class predictions](assets/static_volume/norm_holdout.csv)

| Static model or adjustment | Mean absolute percentage error | Spearman | Copy one bit | Four-bit parity |
|---|---:|---:|---:|---:|
| Unit Gaussian | 12.45% | 0.948 | 16.61 | 39.17 |
| Resample with Gaussian standard deviation 1.75 | 6.53% | 0.932 | 21.84 | 41.55 |
| Multiply the unit prediction by 1.13589 | 3.33% | 0.948 | 18.86 | 44.49 |
| Observed SGD | | | 17.56 | 49.05 |

Widening the Gaussian turns a small underestimate for copy into an overestimate while still undershooting parity. It reweights radii differently within each task. A common multiplier preserves the ranking and adds more in absolute terms to larger predictions. This is empirical calibration. **Neither adjustment changes SGD initialization.**

We reused the same scale without refitting on 64 other classes outside the original 33, with 32 initializations each. At a different BCE threshold, 0.0191266, the standardized radius errors were 8.78% for the unit Gaussian and 2.23% for standard deviation 1.75. Scoring the latter on the raw Euclidean norm $\sqrt{\|h\|_2^2+\|o\|_2^2}$ gave 21.04% error. No single accuracy figure applies across rules, thresholds and coordinates. [Transfer and fixed layer ratios](assets/static_volume/norm_transfer.csv)

### Can SGD endpoints identify a layerwise Gaussian? {#norm-layers}

Changing a common standard deviation only reweights radii. At a fixed radius all directions have the same prior weight. Even after restricting to passing directions, this common factor cancels on normalization. Changing how the norm is split between layers at that radius requires a directional preference, for instance different scales for the two layers.

An accurate total norm can hide a poor split between layers. A separate calibration used SGD first crossings on 48 rules. We estimated the relative scale using directions that preserve training outputs and set the absolute scale with an additional assumption about the readout null space. The resulting **candidate** Gaussian has hidden and readout standard deviations of approximately 0.57579 and 0.92956 in the same $z$ coordinates. These are not the ratio of the final layer norms.

We compared two rules outside the fit, already examined in [E37](experiments/e37.html): `0x0018` and `0x0FFA`. Each used 32 SGD seeds at BCE thresholds 0.03, 0.01 and 0.004. Static sampling started at each prior, not at trained weights. We averaged the raw ratio $\|o\|_2/\|h\|_2$ across networks and weighted the six conditions equally. The last column asks what fraction of SGD ratios fell inside the central 90% interval predicted by each static model.

| Measure | Absolute error of mean ratio | Absolute error of mean raw norm | Ratio coverage |
|---|---:|---:|---:|
| Unit Gaussian | 0.3175 | 0.969 | 0% |
| Layerwise Gaussian | 0.0250 | 0.423 | 70.3% |
| Layerwise Gaussian, new sampling pools | 0.0337 | 0.431 | 64.1% |

**Better means do not imply matching distributions.** Both layerwise runs underestimated the raw total norm. The thresholds shared training trajectories and the repeat changed sampling pools, not rules. Some pools also disagreed substantially on absolute volume. A layerwise scale helps describe the split for these two tasks, but this does not identify a unique Gaussian law for SGD. [Six comparisons and coverage](assets/static_volume/norm_layers.csv)

### What survives a change of optimizer or initialization? {#norm-controls}

**Optimizer.** Compare first crossings at BCE 0.0191266 for 54 rules with 32 paired initializations each. Across 14 update settings, ranks of mean squared standardized norms for 33 classes correlated 0.984 to 1 with baseline SGD. Yet in all 1,728 pairs Adam at 0.01 had a larger hidden norm and a smaller readout norm than SGD at 0.1. Adam had a larger raw total norm in 1,713 pairs but a smaller standardized total norm in 1,489. [Optimizers and coordinates](assets/static_volume/norm_optimizers.csv)

**Starting weights.** Now scale SGD initialization itself, preserving directions and batch order. Still measuring in the same $z$ coordinates at BCE 0.01, the mean radius went from 9.75 to 39.72 under default initialization. With the initial standard deviation multiplied by 8, it went from 78.01 to 83.88 among successful runs; 23 others did not reach the threshold in 30,000 steps. These are arithmetic means over successful trajectories. Starting scale, static reference scale and first-crossing radius are distinct. [Initialization controls](assets/static_volume/norm_init.csv)

## Where does simplicity bias in logic gates come from? {#logic-gates}

**Move the second input of AND from bit 2 to bit 3.** The rule still takes the AND of two bits, and 4 rows are still positive. Yet in the tree below, the extra cost of higher precision rises from 55.24 to 82.42 bits, more than for AND of all four inputs. One lower gate can combine the first two bits. After the move, both branches must send information.

We use the gates from [Deep Differentiable Logic Gate Networks (DLGN)](https://arxiv.org/abs/2210.08277) by Petersen et al. in small circuits designed for static comparisons. Gate A reads bits 1 and 2, B reads 3 and 4, and C reads A and B. Each gate has 16 binary Boolean operations. **Hardening** selects the highest-scoring operation per gate. The **soft output** mixes the operations with softmax weights at temperature 1. We compute mean BCE over 16 equally weighted rows. The hard counts below are exact. Soft costs come from numerical integration over 48 independent standard Gaussian scores. We did not train these circuits or reproduce the paper's large classification experiments.

| Target | Hard configurations / 4096 | K(0.01) | K(0.001) | Extra cost (bits) |
|---|---:|---:|---:|---:|
| Constant 0 | 452 | 37.31 | 62.99 | 25.68 |
| Copy bit 1 | 44 | 85.45 | 140.77 | 55.32 |
| AND(1, 2) | 44 | 85.29 | 140.53 | 55.24 |
| AND(1, 3) | 4 | 124.76 | 207.18 | 82.42 |
| Four-bit AND | 4 | 110.96 | 189.04 | 78.08 |
| Four-bit parity | 4 | 139.46 | 226.02 | 86.56 |

![Left: input groups in the tree. Right: extra costs for three AND tasks relative to the first task in each model.](assets/static_volume/gates_en.png)

The right panel normalizes each model by its own AND(1, 2) cost increment. The prior of the dense 4→16→1 tanh MLP is invariant to input column permutations. Both two-input ANDs share one equivalence class, with an extra cost of 138.56 bits in the repeat scan, versus 245.39 for four-bit AND. **The two bits on separate branches cost more than all four in the tree, but less in the dense network.** We compare rankings within each system, not training efficiency across systems. [Matched tasks](assets/static_volume/gate_rules.csv)

### Why can contraction differ with 4 hard solutions each? {#gate-sharing}

Before integrating, ask which rows a single lower-gate error affects. Four-bit parity combines two XORs with another XOR: flipping either branch always changes the answer. Four-bit AND combines two ANDs with another AND. The other branch returns 1 on only a quarter of its inputs, masking the error in all remaining cases. In AND(1, 3), half the errors pass through. This predicts the ordering of the last three cost increments in the table. **What matters is how far errors propagate, not just how many gates have to be controlled.**

The 0.01 threshold is already below $\ln 2/16$, so every qualifying soft network gets every sign right. Tightening to 0.001 increases the cost advantage of four-bit AND over four-bit parity from 28.50 to 36.97 bits. Using unrounded costs, the ratio of qualifying volumes grows by another factor of about 356. This compares **two targets, each constrained on the full table**. It is not a vote under one training set, and eliminating further classification errors cannot explain it.

**Does sharing a computation save paying for it twice?** Give each class its own output gate. For XOR versus AND(1, 3) across branches, the two votes can share one pair of lower gates or use separate pairs. We predicted that separate pairs would roughly double the local cost gap associated with error propagation. Across 5 precision levels, the [voting data](assets/static_volume/gate_votes.csv) give ratios of separate to shared gaps from 1.996 to 2.007. The quantity is $d(K_{\rm XOR}-K_{\rm AND})/dt$, not a doubling of the total slope. The circuits have 6 and 4 gates respectively. Classification loss has a floor, so here $t$ is defined using an excess budget above the floor. See the [verification guide](assets/static_volume/guide_en.md).

### Does the ability to express every rule determine preference? {#gate-controls}

**Full support can favor parity.** The hard tree realizes only 520 of 65,536 four-bit tables. Instead take three inputs and wire $G(C(A(x,y),s),D(B(x,y),s))$. Enumerating $16^5$ hard configurations covers all 256 tables. Parity, majority and a selector (if $s=0$ return $x$, otherwise $y$) each use all three inputs and have balanced labels. They have 4,192, 384 and 256 hard implementations respectively. For fixed $x,y$, list the pair of answers at $s=0,1$. Parity needs only 01 and 10, majority needs 3 pairs, and the selector needs 4. Only parity can transmit all the necessary distinctions through one intermediate bit.

**Full support can also be neutral.** For four inputs, let the first two bits select one of four gates by fixed routing. Feed the remaining bits to that gate. Flipping one target row permutes the 16 candidate operations of the selected gate. With i.i.d. scores this preserves the measure and complements the soft output on just that row. All four-bit tables therefore cost the same at every BCE threshold.

**The same hard preferences can give different contraction curves.** Return to the three-gate tree and use independent unit exponential scores. Hard choices remain equiprobable per gate. For four-bit AND, local $\kappa$ goes from 3.06 to 3.01, versus 20.50 to 26.59 under Gaussian scores. Its advantage over four-bit parity under exponential scores barely changes, from 4.05 to 4.03 bits. Prior preference, differential contraction under tighter loss, and near-exponential shape are separate tests. [Integrals under both measures](assets/static_volume/gate_windows.csv) · [What makes a bias useful across tasks?](ait-connections.html#useful-bias)

The [two-reference network without matrix multiplication](interpretability.html#dual-reference) offers another example. Even for a single-bit copy, changing the target from the middle bit to the leftmost bit changes its frequency at initialization. This measures output signs, not volume contraction as BCE tightens.

## Rule duels: move the same layer to the other side {#duel-depth}

Extending [E34](experiments/e34.html), each branch sees its own 4 bits. Train only on the 128 inputs where the rules agree. On the other 128, which side does the network follow? There is no additional ground truth. Both tanh branches have width 16 and feed one linear readout. Each cell averages 256 full-batch Adam runs at the first mean BCE at or below 0.001. Each run is scored by the fraction of conflicting rows matching the left rule.

| Left vs right | One each | Two left, one right | One left, two right |
|---|---:|---:|---:|
| Three-bit parity vs two-bit XOR | 20.94% | 99.71% | 0% |
| Two-bit XOR vs three-bit majority | 12.99% | 96.40% | 0% |
| Two-bit XOR vs selector | 80.33% | 100% | 0% |

![Left-rule matches on conflicts and differences in full-table cost in three duels](assets/static_volume/duel_en.png)

*Figure 5. Left: choices after training. Right: a retrospective static cost comparison with complete targets. The two asymmetric networks both have 465 parameters; the equal-depth baseline has only 193.*

The matched-budget comparison is between the last two columns. The deep and shallow branches kept their respective initializations while exchanging tasks. With preference defined by a strict majority of conflict rows, all 256 pairs per duel switched with the deeper branch. The three duels reuse initializations, not 768 independent tasks. With all 256 labels supplied in the first duel, Neural K for the left / right complete targets went from about 1,443 / 1,180 bits at equal depth to 744 / 1,179 bits after deepening the left branch. **Which rule costs less depends on where the network can perform the extra computation.**

Direct sampling on the agreement set $D$ did not reliably forecast the votes. For equal-depth XOR versus selector, SMC gave about 11.3% versus Adam's 80.3%. Another warning comes from the first duel with a deeper left branch. Nonnegative losses imply $K_D(0.003)\le K_{\rm full}(0.001)$: mean loss at most 0.001 on the full table implies at most 0.002 on the agreement set. Direct estimates of about 983 versus 744 bits violate this inclusion. Sampling routes also disagree. We cannot attribute the entire discrepancy to the optimizer or treat two full-table volumes as betting odds. [Threshold data](assets/static_volume/duels.csv) · [Paired swaps](assets/static_volume/pairing.csv)

## Feature learning from a static perspective {#features}

### From one slope to a matrix of hidden relationships {#transfer-map}

The same training-row weights can predict more than a scalar slope. Let $B_D$ be the signed training rows and $B_X$ the **unlabeled** unseen rows. Average within the passing population before computing

$$
P=\mathbb E[B_XB_D^\top]\left(\mathbb E[B_DB_D^\top]\right)^\dagger .
$$

This describes how hidden features transfer signals from training rows to other inputs. We used 10 partial tables each for three and four bits, with half the inputs labeled. We recorded matrix forecasts, then used 640 fresh chains to compare **differences in rates of change** between a fixed total norm sphere and a Gaussian. The median directional cosine was 0.9893; pooled squared error was 5.77% of the no-change forecast's error. Computing a matrix per network before averaging gave 0.9552 and 21.33%. The averages are not interchangeable. Both sides of this test are static populations, not classification accuracy. [Matrix tests by table](assets/static_volume/transport.csv)

Can we also predict how **trained networks** will respond? The [feature learning and interpretability study](static-features.html) tests selected readout sign flips, reuse on new tasks and MNIST features after removing directions directly accessible to the classifiers.

### What survives a change of readout? {#reuse}

If selection changes the organization of computation, we should be able to test it with a question the original task never asked. We screened single-hidden-layer tanh networks on XOR of the first two bits. We then discarded the old readout, attached an independent Gaussian random readout and asked it to copy an input bit.

Draw two distinct inputs uniformly. Given that the new head gets the first point right, what is the probability it gets the other right? Each head is drawn from a distribution with success probability 1/2 at a single point, so conditioning on that success does not reweight the hidden features. No new classifier is trained; the result is not XOR accuracy.

| Complete five-bit table, source BCE ≤ 0.001 | Random hidden layer | XOR-conditioned hidden layer |
|---|---:|---:|
| Copy first bit | 51.50% | 58.06% |
| Copy second bit | 51.50% | 58.07% |
| Copy bits three through five, mean | 51.50% | 48.99% |

Across the 32 uniform rows, **each bit individually is independent of the XOR label**. Yet a new head can more easily use the two participating bits. This 5→16→1 experiment averaged 12 sampling pools. It tests new tasks, not new inputs.

In a four-bit control, XOR constrained only the eight rows with decimal indices 2, 4, 6, 7, 9, 10, 12, 15 (most significant bit first). Both probes came from the other eight. The second and third bits have matching joint label counts with XOR within the observed set and again within the unseen set. Both start at 49.52% with random features. At a BCE threshold of 0.001, copying the second bit reaches **55.20%** and copying the third **46.17%**. [Readout results by bit](assets/static_volume/reuse.csv)

These follow-up comparisons show that features selected by the original task change the difficulty of other computations. Reuse depends on the new demand. Some tasks become easier, others harder. No individual neuron need encode an explicit symbol.

### Can we predict MNIST features before training? {#mnist}

The earlier comparisons are between static populations. Here the test is stronger: **record the static forecast first, then train**. We constrained a 784→256→10 tanh network with 203,530 parameters on 1,000 MNIST images (100 per digit). Weight and bias standard deviations were 1/28 and 1/16 in the two layers. Full-network Hamiltonian Monte Carlo and readout-radius integration estimated the population with mean training cross-entropy at most 0.05. The sampling chains did not start from trained weights.

We set aside another 500 images outside the constraint. Write $H$ for the hidden activations on these images, $G=HH^\top/256$ for their similarity matrix and $G_0$ for its mean under the random prior. For each of the static and trained populations we computed the average change

$$
\Delta=J(\mathbb E[G]-G_0)J,\qquad
J=I-\frac{\mathbf 1\mathbf 1^\top}{500}.
$$

Multiplication by $J$ on both sides removes each neuron's average response across images. Without pairing individual neurons, we can ask which images become more alike in hidden space and which become less alike.

![MNIST predictions and the mean of 64 SGD runs, with a shared scale for changes in similarity by digit pair](assets/static_volume/mnist_en.png)

*Figure 6. Each axis indexes digit classes. Orange indicates increased similarity and blue decreased similarity. Each cell averages 50 × 50 image pairs. Both maps use the same color scale. Scores below use the full 500 × 500 matrices.*

| Matched training CE = 0.05 | Direction cosine | Observed / predicted magnitude | Relative error |
|---|---:|---:|---:|
| Primary test: 64 SGD runs, momentum 0.9 | 0.974 | 2.336 | 59.1% |
| Paired follow-up: 32 runs, same settings | 0.972 | 2.344 | 59.4% |
| Paired follow-up: 32 runs, layer-scaled steps, no momentum | 0.991 | 1.011 | 13.4% |

Direction cosine compares the flattened change matrices. Magnitude is the Frobenius norm. Relative error divides the norm of their difference by the observed norm. **A cosine of 0.974 means the pattern of changes aligned closely, yet the observed magnitude was 2.34 times the prediction.** This is neither accuracy nor 97.4% of variance explained.

In the primary test, further removing the mean within each digit left a cosine of 0.908. Without any centering it was only 0.465. For the incremental change from training CE 0.30 to 0.05 alone, it was 0.689. The static forecast performs quite differently across components.

The follow-up set the hidden-to-readout learning rate ratio to 256/784 and removed momentum. The magnitude gap narrowed substantially, but a matrix discrepancy remained. **Static volume can predict some learned feature relationships without uniquely determining the training outcome.** This comparison does not establish the same correspondence for other architectures or training methods. [Scores and controls](assets/static_volume/mnist.csv) · [Digit-pair means](assets/static_volume/digit_pairs.csv)

A further test removes the directions directly accessible to classifiers trained on true and permuted labels, then compares [the remaining 238 dimensions](static-features.html#joint). It asks which task-dependent features, patterns of reuse and intervention effects the static distribution can still predict.

## Scope and verification {#checks}

This study takes [competition between functions](theory-core.html) a step further: even when the complete function is fixed, implementations compete. Slope plateaus, responses across layers and reuse on new tasks reveal different aspects of this selection. Their evidence differs. Conditioning and smooth response identities are mathematical relations. The quantitative plateau mechanism was checked by integration in a two-point model. Four-bit rules, small irregular graphs and MNIST provide evidence under their respective protocols.

A related approach is [Beyond NNGP](https://arxiv.org/abs/2602.22925) by Papagiannouli, Trevisan and Zitto. It treats predictors and internal kernels jointly in a large-deviation framework for wide Bayesian networks. Here the width is finite and fixed, the loss threshold varies, and we measure the mass of the entire passing population. These limits are not interchangeable.

[Download 50 tables, field notes and checks](assets/static_volume/evidence.zip) · [Data guide](assets/static_volume/guide_en.md). After extraction, `python check.py` (NumPy and SciPy) reintegrates the two-point model, enumerates three- and five-gate hard circuits and checks soft-gate summaries, the KL decomposition, norm calibration, backtests, duels and rankings. To redraw the 9 figures, `python figures.py` also requires Matplotlib and a Chinese font. The package does not contain particle weights or original images and cannot rerun training or full sampling.

### Mathematical contributions and review {#derivations}

The author helped guide the overall research direction, particularly the exploration of pressure balance. GPT-6.3 Astra took the lead in the mathematical formulation and derivations concerning exponential contraction, pressure balance, and the application of arithmetic tensor geometry in this project. The author has not yet reviewed all the derivations in full and will continue to study, clarify, and develop this work. For arithmetic tensor geometry this concerns our application to networks, not the mathematics of the cited papers. The verification package checks calculations and numbers, not independent proofs.

AI prepared this page from research notes and results dated December 14 to 21, 2026. It awaits author review. [Research narrative](index.html) · [Core theory](theory-core.html) · [Research updates](research-updates-latest.html)
