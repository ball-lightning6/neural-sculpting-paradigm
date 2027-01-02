# Can Static Volume Explain Feature Learning?

A network gets all 32 answers right. Keep its inputs fixed, do no more training, and reverse the signs of selected connections from hidden units to the output. Will it start answering a different question? Before seeing a fresh set of trained networks, static sampling predicted that **accuracy on the other question would rise from 50% to about 68%**.

This asks more of an explanation than recovering the original answers. We select a population in parameter space using a specified prior and loss threshold, examine its internal computations and test whether that account predicts an intervention on trained networks. **No trained endpoint initializes the sampler. No unit-by-unit match is required.**

[Sign flips](#switch) · [Reuse on a new task](#transfer) · [Two derivations](#selection-proof) · [MNIST beyond the readout](#joint) · [Where training differs](#path) · [Verification](#checks)

**Independent experiment · 2027-01-02**: [MNIST CNN features and interventions](mnist-cnn-features.html). Beyond the five-bit switch and a single hidden layer, can static predictions distinguish how a convolutional network responds to different renditions of the same digit?

**December 21, static controls:** [Fixed marginals, changing coordination](#complements) · [Shared cycles](#ring) · [Swaps that preserve signs](#same-sign)

[From local interventions to global explanations](interpretability.html#translation): if we know what each unit responds to, can we assemble a full account of the reasoning in human terms?

The [static volume study](static-volume.html#selection) asks how much probability passes a threshold. Here we ask a second question of the same population: what happens if we change part of a network? Fix the architecture, training set and prior $\mu$. Let $T$ be the intervention and $a$ the score afterward. The forecast is

$$
\widehat a=\frac{\int_{\{L(\theta)\le\epsilon\}} a(T\theta)\,\mu(d\theta)}
{\mu\{L(\theta)\le\epsilon\}} .
$$

Eligibility depends only on the original task. We do not select networks again based on how well the intervention worked. We can compute this average before seeing new training results, then check the prediction on independent runs.

## Swapping two questions {#switch}

The five inputs are signs, ±1. Write the products of the two pairs as $u=x_1x_2$ and $v=x_3x_4$. A switch $c$ selects the question. The network receives labels only for the original task.

| Switch | Original task | Swapped task |
|---|---|---|
| +1 | First product | Second product |
| −1 | Second product | First product |

The targets agree on 16 rows and disagree on 16. A perfect original solution is exactly half right after the swap. The main experiment scales the first input pair to 0.7 while retaining labels computed from the original signs. This breaks the symmetry between the input blocks.

The network is a 5→16→1 tanh model with biases. Whitened coordinates are independent standard Gaussians, with hidden and output affine maps divided by $\sqrt 5$ and 4. At mean binary cross-entropy (BCE) at most 0.004 over the 32 rows, we compare two static estimates with three full-batch training protocols. The main estimate uses 12 sequential Monte Carlo (SMC) pools of 512 particles each. A second uses 12 groups of annealed chains without particle replication. Whitened SGD updates the standard Gaussian coordinates above; ordinary SGD updates the physical weights.

### Which connections should change? {#sign-rule}

For each hidden unit inspect only the incoming switch weight $w$ and hidden bias $b$. If $|w|>|b|$, multiply its outgoing weight by −1 and leave everything else alone. **No input switch, output bias or training step changes.**

Why these units? Their offsets $b+w$ and $b-w$ have opposite signs. Simultaneously negating all four content inputs preserves the product. Since tanh is odd, the average response to that product, $s(a)=\mathbb E[u\tanh(r^\top x+a)]$, obeys $s(-a)=-s(a)$. The offsets usually differ in magnitude, so the sign test suggests a grouping but does not by itself predict behavior.

For each group's contribution $z_j$ to the logit, compute $\mathbb E[u z_j]$ and divide by the original network's $\mathbb E[u z]$ when that attribute is required. Average over both attributes. The main static estimate gives:

| Group contributions | Unselected | Selected, before flipping | Interaction |
|---|---:|---:|---|
| Attribute needed | +0.495 | +0.505 | Add |
| Attribute not asked for here | +0.247 | −0.247 | Cancel |

This explains why a sign flip might expose a canceled signal. It does not turn an average signal into accuracy. We actually flip each static sample, score every row, then average under the conditional distribution.

![Swapped-task accuracy after targeted and random sign flips in static and newly trained networks](assets/static_features/switch_en.png)

*Figure 1. Targeted flips versus flipping the same number of random connections on the same task. Lines show 95% intervals for the targeted operation. Each training protocol uses the same 128 fresh initializations.*

| Population | Swapped accuracy | 95% interval | Random flips |
|---|---:|---:|---:|
| Static SMC | 67.83% | 67.29% to 68.36% | 50.01% |
| Static chains | 67.74% | 67.26% to 68.21% | 50.01% |
| SGD | 63.45% | 62.18% to 64.73% | 49.87% |
| Whitened SGD | 65.28% | 64.08% to 66.49% | 49.99% |
| Adam | 70.61% | 69.18% to 72.04% | 49.96% |

**The direction was right, not the exact numbers.** The grouping was a post hoc discovery from the previous experiment. We locked the intervention, scoring and static forecasts before training on these 128 fresh initializations. Intervals describe variation across pools, chain groups or starts for this task, not sampling bias or variation across tasks.

The random control used 256 draws per network. A subsequent exhaustive check considered every equal-size subset per trained network, totaling 4,227,522 choices. The selected intervention beat its own random mean in 378 of 384 results, yet **none got all 32 swapped rows right**. The three protocols share starts, so these are not 384 independent initializations. [Interventions and contributions](assets/static_features/swap.csv) · [Exhaustive control](assets/static_features/exact.csv)

### Identical outputs, different interventions {#twins}

Two constructed networks have identical logits on all 32 rows, the same readout, layer norms, input-column norms and bias norms. We flip the same 8 positions. One scores 50% on the swapped task, the other 100%.

The first has a target signal of 2.913 after the flip but a common offset of −3.018, placing every row below zero. The second has a signal of only 0.131 but an offset of −0.032, enough to separate the rows. **Original outputs and norms do not specify internal coordination.** Nor does constructing two solutions tell us which is more common. That is a probability question. The verification script rebuilds both from parameters. [Construction and norms](assets/static_features/twins.csv) · [After flipping](assets/static_features/twins_flip.csv)

## What can a single branch miss? {#complements}

The sign intervention above compares a static forecast with training outcomes. The next two controls use **static qualifying populations only**. They ask what a probe of one branch at a time might miss.

Use the [task with four auxiliaries](static-volume.html#shared-feasibility). The label is $x$ and the main branch sees the answer mixed with interference. Even together the auxiliaries do not know $x$, but they can correct the interference. Two paths inside the first auxiliary each have two initially independent, equally likely settings A and B. On 16 equally frequent addresses, opposite settings give 1 unit of correction everywhere. Matching settings give $-1,1,3$ units on a quarter, a half and a quarter of the addresses, respectively. The other parameters are independent of the switches and integrated under the [five-coefficient measure](static-volume.html#coordination). The mean correction is the same, but a mismatch in the required relation spreads out the scores. At fixed remaining coefficients convexity of BCE makes the complementary setting no worse.

Renaming both settings together preserves qualification. Each switch in isolation therefore remains evenly split at every threshold. Yet at mean BCE thresholds 0.3, 0.1, 0.01 and 0.001, the complementary shares are **64.69%, 92.81%, 99.86% and 99.995%**. At the last threshold, independently redrawing one switch from its prior leaves only about 50.005% qualified. The relationship between the choices has changed. This does not say that every weight in the network retains its prior marginal. [Complementarity and intervention](assets/static_features/complements.csv)

![Each switch remains evenly split while the complementary combinations take almost all the mass](assets/static_features/cooperation_en.png)

### Can breaking the same link reverse the effect? {#ring}

Join four switches in a cycle. Each edge represents a group of training rows. Task A asks for equal neighbors throughout. Task B asks for opposite settings on the last edge only. A satisfied relation gives a uniform correction; a violation gives the dispersed correction above. Remove any edge and the switches along the remaining chains can be relabeled to map one task to the other. **All 14 nonempty proper subsets have identical loss distributions across tasks.** With all four edges present, B must have at least one conflict.

Give the last call an independent switch. Enumerating the normalized prior shows that both open chains have qualifying probability equal to the arithmetic mean of the two closed-cycle probabilities. At mean BCE threshold 0.001, A retains **0.5004 times** its original probability, while B gains a factor of about **704**. Sharing saves an independent choice in one case but binds incompatible requirements together in the other. No training rows were removed in this intervention. [Subset enumeration](assets/static_features/ring_subsets.csv) · [Closed and open chains](assets/static_features/ring.csv)

## What survives if every readout keeps its sign? {#same-sign}

Remove the hand-assigned branches. Take the eight equally frequent combinations of independent signs $x,P,Q$ and feed $(x+0.8PQ,P,Q)$ to a bias-free $3\to4\to1$ ReLU network. The label is $x$ and all 16 weights are independent standard Gaussians. The first input alone gets every sign right but has magnitude only 0.2 on four hard rows. Does the network still use the other two?

In the population with mean BCE at most 0.001, set the first input to zero and measure $-\mathbb E[PQ f(0,P,Q)]/t$, where $t=-\ln\epsilon$. A network using only the first input gives zero. Two integrals give 0.8572 and 0.8575, indicating a response opposite to the interference. Masking the reading is an off-training-set diagnostic, not accuracy against a known label.

Condition on qualifying networks with exactly two positive and two negative readouts. This subgroup accounts for nearly all estimated mass at both thresholds. Exchange the two positive magnitudes and also exchange the two negative magnitudes. The hidden computations, each readout sign and the layer norm are unchanged. Count the **fraction of networks that still classify all eight rows correctly** separately from the **fraction still meeting the original mean BCE threshold**.

| Swap within each sign class | Threshold 0.001: all correct | Still qualify | Threshold about 0.00000614: all correct | Still qualify |
|---|---:|---:|---:|---:|
| Original readouts | 98.75% | 27.00% | 99.94% | 19.51% |
| Balance lengths first, then swap readouts | 99.94% | 60.17% | About 100% | 60.37% |
| Effective strengths at fixed directions | 97.56% | 27.54% | 99.89% | 26.46% |

Why the last two rows? For $v_i\,{\rm ReLU}(w_i^\top x)$, multiplying $w_i$ by a positive number and dividing $v_i$ by the same number preserves the function on every input but can change the result of a subsequent swap. The second row first equalizes the two lengths of each unit. The third fixes $w_i/\|w_i\|$ and swaps $v_i\|w_i\|$, eliminating that unit's positive rescaling ambiguity. These change the intervention, not the population originally selected.

We predicted the sign versus precision distinction in the first row before testing it. The other rows are follow-up controls. **Classification can miss coordination that supports precision. Raw parameter swaps can also mistake a choice of scale for a feature.** Subtracting retention rates across interventions does not give causal shares. Transfer to trained models is a separate question. [Two integration coordinates](assets/static_features/reconnections.csv) · [Effective strength checks](assets/static_features/unit_swap.csv) · [Mathematical contributions and review](static-volume.html#derivations)

## Why is an attribute useful where it is not requested? {#transfer}

Return to the observation that led to the flip test. When the switch asks for the second product, the first is unrelated to the correct answer on these 16 rows but useful in the other context. Compare it with a cross-product **never requested in either context**. Start with symmetric inputs and equal loss weights.

Center each column of the hidden activation matrix $H$ within each half. For a balanced ±1 attribute vector $a$, the share of energy along the attribute is $R(a)=\lVert a^\top H\rVert^2/(16\lVert H\rVert_F^2)$. The table averages measurements made separately in each context. It does not report accuracy.

| Population | Needed here | Needed only elsewhere | Never asked |
|---|---:|---:|---:|
| Untrained | 0.64% | 0.61% | 0.66% |
| Static SMC | 14.34% | 4.74% | 0.023% |
| Static chains | 14.21% | 4.54% | 0.030% |
| SGD | 11.99% | 3.82% | 0.143% |
| Whitened SGD | 14.18% | 4.07% | 0.070% |
| Adam | 14.76% | 4.35% | 0.064% |

### Change the loss weights, not the answers {#reweight}

Return to encoding 0.7. Use $L_\lambda=\sum_i(1+\lambda c_i)\ell_i/32$ to change the weight ratio between contexts from 1:3 to 3:1. Even a mistake on a least-weighted row costs at least $\ln 2/64$ on average, above 0.004. Every passing network still gives exactly the same answers.

Measure each product where it is not requested. The change in their difference $D=R(u\mid c=-1)-R(v\mid c=+1)$ tracks a shift in representation. Separately, freeze the backbone and fit a linear readout to each new question on 8 rows, testing on the other 8. Measure how the difference in their accuracies shifts. Both columns report **3:1 minus 1:3, in percentage points**.

| Population | Change in energy gap | Change in new-head accuracy gap |
|---|---:|---:|
| Static SMC | +2.56 | +21.77 |
| Static chains | +2.48 | +19.42 |
| SGD | +1.86 | +8.80 |
| Whitened SGD | +2.96 | +14.89 |
| Adam | +4.52 | +34.60 |

![Changes in the hidden energy gap and new-head accuracy gap when only loss weights change](assets/static_features/transfer_en.png)

*Figure 2. Two measurements of one intervention. The right panel exhausts 1,296 balanced splits as a post hoc sensitivity check. New-head and energy measurements come from the same networks, not independent discoveries.*

Both measures favor the upweighted attribute, but by different amounts. The holdout concerns **labels for a new attribute**, not inputs unseen by the backbone. Sampling adds another limitation. At equal weights with encoding 0.7, the two static estimates of $D$ are −0.88 and −1.88 percentage points. Particle replication loses lineages, while nonreplicating chains show slow drift. Agreement on a change does not ensure agreement on levels. [Energy and grouping](assets/static_features/tasks.csv) · [New heads](assets/static_features/heads.csv) · [Sampler disagreement](assets/static_features/routes.csv) · [Drift](assets/static_features/drift.csv)

### Does the original network use the feature? {#ablation}

In the half not asking for an attribute, select the two units with the largest absolute association to it, ignoring the readout. Replace them by their respective means from that half. Measure the relative drop in mean signed margin in both contexts. Match control units by ranks of activation standard deviation and absolute output weight.

In static SMC, when the attribute matters, selected and matched units cost 25.80% and 13.14% respectively; when it does not, they cost 0.29% and 12.87%. For ordinary SGD the figures are 37.54% and 15.62%, then 1.26% and 20.63%. **The relative harm reverses with context**, also in the other training protocols. A small mean shift can mask large changes on individual rows. Where the attribute matters, replacing selected units flips 1.40% of rows to wrong answers in SMC versus 14.73% in SGD. [Replacement controls](assets/static_features/ablation.csv)

## What follows without simulation? {#selection-proof}

Both results below use symmetric inputs and a Gaussian prior. The first explains why features required in the current context strengthen. The second isolates reuse by introducing independent heads. Neither assumes exponential contraction, and neither implies the sign-flip accuracy above.

### One readout: why are weak features rare? {#target-bound}

In the original equally weighted task, let $y_i$ be the requested label on one half, $h_i$ the hidden activations, $s=\sum_i y_i h_i/16$ and $E=\lVert s\rVert^2/16$. Unlike the earlier share, this quantity is not divided by total activation energy. Write $E_+,E_-$ for the two halves. Each has prior mean about 0.001956. A separate conservative bound gives

$$
\Pr\{\min(E_+,E_-)\le0.008\mid L\le0.004\}<10^{-100}.
$$

**Numerator.** Passing the full table implies mean BCE at most 0.008 on each half. Convexity gives a mean signed margin of at least $-\ln(\exp(0.008)-1)>4.82$. Labels balance, so the bias cancels. Conditional on hidden features, a prior readout gives a centered Gaussian mean margin of variance $E$. A union bound over the halves puts the joint mass of passing with a weak feature below $2\exp[-4.82^2/(2\times0.008)]$.

**Denominator.** Passing is itself rare, so the numerator is not enough. For each attribute let $p$ be the switch value at which it is requested, with inputs $x_i,x_j$. Make two copies per sign pair $a,b\in\{-1,+1\}$ with these units and whitened readout weights, and zero output bias:

$$
h_{pab}=\tanh\{1.4[a x_i+b x_j-(1+pc)/2]\},\qquad
v_{pab}=\frac{2\times 5.78\,ab}{3\tanh(1.4)-\tanh(4.2)} .
$$

These 16 units give margin 5.78 on every row. The whitened parameter norm is below 34.23. Since tanh has slope at most 1, a Euclidean perturbation of radius $h$ changes each logit by at most $h\sqrt{17+(6/5)\lVert v\rVert^2}/4<7.72h$. The entire 113-dimensional ball of radius 0.03 therefore passes. Multiplying its volume by the smallest prior density inside gives

$$
\Pr(L\le0.004)\ge
\frac{0.03^{113}\exp[-(34.23+0.03)^2/2]}{2^{113/2}\Gamma(113/2+1)}>e^{-1200}.
$$

Dividing gives the bound. Weak features could pass with very large readouts, but their combined mass is much smaller than that of one explicit ball. This is a probability bound, not an empirical frequency or a significance test.

### Independent readouts: why can reuse be selective? {#new-heads}

Change the experiment. Select only on the first context, asking for $u$. In the second, test $u$ or $v$ with a **fresh independent head**. The contexts share only the content weights $W$. Independent Gaussian bias and switch weights of equal variance make the two offsets $b+w$ and $b-w$ independent and identically distributed as well.

Given $W$, let $q_u,q_v$ be the probabilities of passing after drawing local parameters and a readout. Write $A_u$ for success in the first context, $B_u$ or $B_v$ in the second, and $p=\mathbb E q_u>0$. Exchanging the two input pairs preserves the prior, so $\mathbb E q_u^2=\mathbb E q_v^2$. Conditional independence gives

$$
\Pr(B_u\mid A_u)-\Pr(B_v\mid A_u)
=\frac{\mathbb E[q_u^2-q_uq_v]}p
=\frac{\mathbb E[(q_u-q_v)^2]}{2p}.
$$

The right side is strictly positive here. Connect content weights only to the first pair. The four sign combinations above can implement $u$ but cannot distinguish opposite labels of $v$. For thresholds between 0 and $\ln 2$, this gives $q_u>0=q_v$. With other variables fixed, a continuous output bias hits the exact BCE threshold with probability zero, so the conditional probabilities vary continuously with the content weights. The inequality persists in a neighborhood of positive mass.

The first selection favors backbones that accommodate this kind of head. A fresh head then benefits. The advantage vanishes with no shared backbone or when comparing opposite labels under a sign-symmetric readout prior. **This is a difference in feasibility probabilities, not few-shot accuracy.** The earlier shared-head experiment constrains both contexts at once and does not have this independence.

## MNIST beyond directions the classifiers can read {#joint}

The [earlier MNIST test](static-volume.html#mnist) compared digit classification with an untrained prior. Here we hold the images fixed and use true versus one fixed permutation of the labels. **When only the task changes, which images become more similar in hidden space?**

Training uses 1,000 images, 100 per class. The 784→256→10 tanh network has Gaussian weight and bias scales 1/28 and 1/16. The mean training cross-entropy (CE) threshold is 0.05. We evaluate earlier independent whole-network Hamiltonian Monte Carlo chains on 500 fresh held-out images. Training crosses 2 initializations and 2 batch orders per independent block with 3 protocols and 2 label sets, giving 768 networks in 32 blocks. Layer-scaled SGD multiplies the hidden learning rate by 256/784. Both SGD protocols here use momentum 0.9.

### Why are there 238 dimensions left? {#nullspace}

Each classifier has 10 scores, but a common shift leaves class probabilities unchanged. At most 9 independent score-difference directions matter. For a pair of networks trained with true and permuted labels, take the joint span of both sets of directions. Its dimension here is 18. Project both hidden tables onto the common orthogonal complement, leaving 256 − 18 = 238 dimensions. Moving the activations within this subspace cannot change score differences for either fixed head. **That does not make the remaining features devoid of class information.**

Let $P$ be the projection and $J$ the image-centering operator. Compute a change map per pair, then average over networks:

$$
\Delta=\frac{1}{256}J\left(H_{\rm true}P H_{\rm true}^\top-H_{\rm perm}P H_{\rm perm}^\top\right)J .
$$

Each entry indexes a pair of images; units need not match across networks. Cosine on flattened 500 × 500 matrices measures direction of change, not accuracy or explained variance.

![Direction of static and trained mean changes, including the residual after template removal](assets/static_features/geometry_en.png)

*Figure 3. The same held-out images in the joint complement and after removing three simple templates. Agreement between two runs is not interchangeable with agreement between population means.*

| Comparison | SGD | Layer-scaled SGD | Adam |
|---|---:|---:|---:|
| Two independent runs, cosine | 0.657 | 0.690 | 0.566 |
| Static mean vs one run | 0.743 | 0.786 | 0.652 |
| Static mean vs training mean | **0.913** | **0.942** | **0.863** |
| Simple baseline: negative prior kernel vs training mean | 0.860 | 0.931 | 0.852 |
| Cosine of means after template removal | 0.679 | 0.782 | 0.506 |
| Norm of mean difference / training mean norm on original change maps | 41.2% | 34.3% | 53.6% |

The simple baseline already reaches 0.931 for layer-scaled SGD. We therefore remove three templates from both sides: the centered prior kernel, diagonal and class blocks. The residual correspondence is measurable but substantially smaller. [Populations, runs and protocol comparisons](assets/static_features/geometry.csv)

### Both agreement and discrepancies replicate {#replication}

- The independent unit is a block. For both the original and residual maps, each protocol has 32/32 blocks with positive inner product against the static prediction. A one-sided sign test with Holm correction across 9 tests gives $p\approx2.10\times10^{-9}$. This tests direction, not equality of distributions. [Block tests](assets/static_features/counts.csv)
- Permute image identities within each digit, moving rows and columns together and excluding the diagonal. None of 9,999 permutations per comparison reaches the observed value in any of 6 tests. With add-one and Holm corrections, all give $p=0.0006$. The correspondence distinguishes images of the same digit, though richer input geometry could still contribute. [Permutation tests](assets/static_features/permutation.csv)
- Estimate a discrepancy direction from the first 16 blocks. All 16 remaining blocks deviate in that direction. Even after removing pure rescaling, each protocol still gives 16/16. Chain error, the prior, pairing and training paths could all contribute. These tests concern one training set and one label permutation. [Discrepancy checks](assets/static_features/offsets.csv)

## Where does training differ? {#path}

In the same minibatch experiment, freezing the backbone and fitting a common linear readout gives 89.08% digit accuracy for ordinary SGD versus 84.69% for static samples. Across six handwriting attributes within digits, the figures are 84.65% versus 87.60%. Most of the gap comes from the ink centroid's position. Better performance on one use need not mean better retention of all information. [Utility tests and intervals](assets/static_features/usefulness.csv)

### Remove batch order from the comparison {#full-batch}

A separate full-batch control uses the same 32 starts and all training examples together, without fine-tuning. The early and late phases meet at CE 0.30 and end at 0.05. R uses step size 0.05 for both layers. W scales only the hidden step by 256/784. WW and RR use their respective settings in both phases without momentum. The last row adds momentum 0.9 to R.

| Condition | Class energy in hidden features | Frozen backbone, new head | Original head |
|---|---:|---:|---:|
| Static population | 33.61% | 84.69% | 88.67% |
| WW | 34.17% | 85.04% | 89.09% |
| RR | 38.67% | 86.59% | 89.36% |
| R with momentum | 44.80% | 88.77% | 89.53% |

Class energy compares centered hidden means of the same digit across two held-out panels, normalized by total energy. The new head fits 500 support images and is evaluated on another 500. The original head uses 10,000 official test images. Compare within columns only. With the late phase fixed to R or W, using R early still raises new-head accuracy by 0.74 or 0.89 percentage points respectively. [Training paths](assets/static_features/branches.csv) · [Paired effects](assets/static_features/effects.csv)

![Hidden class energy and decomposition of hard classification errors by training path](assets/static_features/path_en.png)

*Figure 4. Left: how strongly the backbone emphasizes digit classes. Right: two components of single-model error. Stronger class structure, better individual accuracy and a better population mean are different claims.*

For one image let $Z$ be the one-hot vector of a hard prediction, $e$ the true class vector, $p=\mathbb E Z$ the vote frequencies and $Z'$ an independent prediction. Expanding the square gives

$$
\Pr(Z\ne e)=\tfrac12\lVert p-e\rVert^2+\tfrac12\Pr(Z\ne Z').
$$

RR beats static samples by 0.69 percentage points in individual accuracy. The disagreement term improves by 1.02 points while the mean term worsens by 0.33 points. With 16 votes per group the accuracy gap narrows to about 0.21 points. This locates the difference without establishing its cause. [Error decomposition](assets/static_features/breakdown.csv) · [Equal-size votes](assets/static_features/votes.csv)

### A link to pressure balance {#bridge}

Center the 10 mean digit images of the training set. They span a 9-dimensional **input** subspace, distinct from the **hidden** subspace used to remove classifier directions. The mean squared norm of hidden weights along these 9 directions is 2.939 under the prior and 6.411 after conditioning on CE 0.05. A separate evaluation of the [scale response](static-volume.html#response) at the loss boundary gives 6.412. This checks a pressure identity for task-selected features, not another independent accuracy prediction. [Directional pressure](assets/static_features/pressure.csv)

## What does the evidence support? {#checks}

**A static perspective lets us investigate why features appear, which computations can be reused and what interventions should do in trained networks, without specifying an optimization path.** Presence, use and transfer require different evidence. Neither the five-bit experiments nor MNIST show that training samples the static measure or that optimizer effects are generally negligible.

[Download 24 tables, field notes and verification scripts](assets/static_features/evidence.zip) · [Data guide](assets/static_features/guide_en.md). After extraction, run `python check.py` with NumPy and SciPy to rebuild the constructed networks and check the probability bound, intervention controls, averages and statistical tests. To redraw the 5 figures, `python figures.py` also requires Matplotlib and a Chinese font. The package omits images, training weights and sampling chains. Summary tables cannot rerun training or the original permutations.

AI prepared this page from the research records and results of December 20 and 21, 2026. It awaits author review. [Static volume and internal implementations](static-volume.html) · [Core theory](theory-core.html) · [Research updates](research-updates-latest.html) · [Epilogue](epilogue.html)
