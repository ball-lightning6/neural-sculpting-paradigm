# How Static Volume Selects Internal Implementations

Give a network all 16 answers on four-bit inputs. At mean binary cross-entropy (BCE) below 0.004, even a single wrong sign is impossible: one such row would cost at least $\ln 2/16\approx 0.0433$ on average. What still needs to change if the threshold falls to 0.001?

One plausible answer is that **the hidden layer has finished the computation, and the last layer just needs to express more confidence**. We can test that idea. Why does the volume for a fixed rule sometimes [contract almost exponentially](#plateau)? Can we [compute Neural K from internal representations](#representation-cost)? How do parts of a network [share the cost of higher precision](#pressure)? Can that selection predict [features learned in actual training](#mnist)?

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

$I_f(G)$ is the statistical cost of supplying that gain. If it is approximately $C_f+c_fG$ over an interval, the optimal $G$ grows nearly in proportion to $q$, and total cost is close to $C_f+\sqrt{2c_f}\,q$. **This gives one sufficient mechanism for a plateau and leaves a substantive question: why should ordinary networks have such a range of gain costs?** Observing a plateau alone cannot identify that mechanism.

Here, stability of representation means that a pattern of coordination is approximately preserved at a prespecified scale of observation. In the example, it is the spread around a moving center. That pattern needs its own measurement, independent of slope stability.

A counterexample comes from complete three-bit tables in Gaussian networks with three hidden layers of width 16. We measured slopes from BCE 0.01 to 0.001 and from 0.001 to 0.00001, normalizing by each interval's log span. We took the late-to-early ratio per rule, then averaged equally over six nonconstant tasks:

| Activation | Last two hidden matrices independent | Last two hidden matrices tied |
|---|---:|---:|
| tanh | 1.020 | 1.037 |
| ReLU | 0.798 | 0.782 |

At the same unrolled depth, ReLU contracted more slowly in the later interval. Sharing alone does not guarantee a plateau. On a fixed norm sphere there may also be a hard limit on achievable margin. [Per-task slopes, including constants separately](assets/static_volume/depth.csv)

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

## Pressure balance: what is independent of the wiring? {#pressure}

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

*Figure 2. Left: only the short branch scale changes. Right: each point is one intervention. The dashed line is agreement between the first-order forecast and measurement on a fresh sample. The orange point has the wrong predicted sign for the change in volume.*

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

## Feature learning from a static perspective {#features}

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

*Figure 3. Each axis indexes digit classes. Orange indicates increased similarity and blue decreased similarity. Each cell averages 50 × 50 image pairs. Both maps use the same color scale. Scores below use the full 500 × 500 matrices.*

| Matched training CE = 0.05 | Direction cosine | Observed / predicted magnitude | Relative error |
|---|---:|---:|---:|
| Primary test: 64 SGD runs, momentum 0.9 | 0.974 | 2.336 | 59.1% |
| Paired follow-up: 32 runs, same settings | 0.972 | 2.344 | 59.4% |
| Paired follow-up: 32 runs, layer-scaled steps, no momentum | 0.991 | 1.011 | 13.4% |

Direction cosine compares the flattened change matrices. Magnitude is the Frobenius norm. Relative error divides the norm of their difference by the observed norm. **A cosine of 0.974 means the pattern of changes aligned closely, yet the observed magnitude was 2.34 times the prediction.** This is neither accuracy nor 97.4% of variance explained.

In the primary test, further removing the mean within each digit left a cosine of 0.908. Without any centering it was only 0.465. For the incremental change from training CE 0.30 to 0.05 alone, it was 0.689. The static forecast performs quite differently across components.

The follow-up set the hidden-to-readout learning rate ratio to 256/784 and removed momentum. The magnitude gap narrowed substantially, but a matrix discrepancy remained. **Static volume can predict some learned feature relationships without uniquely determining the training outcome.** This comparison does not establish the same correspondence for other architectures or training methods. [Scores and controls](assets/static_volume/mnist.csv) · [Digit-pair means](assets/static_volume/digit_pairs.csv)

## Scope and verification {#checks}

This study takes [competition between functions](theory-core.html) a step further: even when the complete function is fixed, implementations compete. Slope plateaus, responses across layers and reuse on new tasks reveal different aspects of this selection. Their evidence differs. Conditioning and smooth response identities are mathematical relations. The quantitative plateau mechanism was checked by integration in a two-point model. Four-bit rules, small irregular graphs and MNIST provide evidence under their respective protocols.

A related approach is [Beyond NNGP](https://arxiv.org/abs/2602.22925) by Papagiannouli, Trevisan and Zitto. It treats predictors and internal kernels jointly in a large-deviation framework for wide Bayesian networks. Here the width is finite and fixed, the loss threshold varies, and we measure the mass of the entire passing population. These limits are not interchangeable.

[Download 13 summary tables and verification scripts](assets/static_volume/evidence.zip). After extraction, `python check.py` uses NumPy and SciPy to reintegrate the two-point model, compute the KL split, recalculate both forecast errors from the task tables, and check counts, pressure comparisons and matrix errors. To redraw all three figures, `python figures.py` also requires Matplotlib and a Chinese font. The remaining experiments are represented by summary statistics, not particle weights or original images. The package cannot rerun full-network sampling and training on its own.

AI prepared this page from research notes and results dated December 14 to 17, 2026. It awaits author review. [Research narrative](index.html) · [Core theory](theory-core.html) · [Research updates](research-updates-latest.html)
