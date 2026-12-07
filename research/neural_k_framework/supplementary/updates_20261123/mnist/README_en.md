# E39: MNIST classification, label noise, and per-example loss

**On real images, low-loss static sampling gives mean classification performance close to ordinary training. Incorrect labels make fitting harder and leave a per-example loss signal.** Absolute volume estimates are not stable enough for precise, enormous volume ratios to serve as evidence.

## Purpose: representable solutions versus typically selected solutions

A finite training-loss constraint can admit functions with both good and poor generalization. **Finding an arbitrary low-loss solution therefore does not explain generalization; poorly generalizing functions may remain representable.** The question is how reference-measure mass is distributed inside the candidate region, and what predictions result from weighting or sampling those candidates, rather than whether a good solution exists. Weighting or sampling alone guarantees nothing: well-generalizing candidates must carry sufficiently dominant mass.

In this framework, actual training can be viewed as nonuniform sampling induced by initialization, data order, and optimization dynamics. Solomonoff induction instead mixes the predictions of compatible programs using prior weights. Both accounts consider candidate weights, but selecting a solution and averaging predictions are different operations. **This does not establish that SGD samples the particular static conditional measure used here.** Comparing their predictions is part of testing that relationship; see the [AIT account]({{root}}ait-connections.html).

### From a Single Sample to a Deep Ensemble {#deep-ensemble-prediction}

**Deep ensembles connect these two operations: a single training run uses one sampled explanation, whereas averaging predictions across independent seeds approximates mass-weighted prediction over the training-induced function distribution.** Equal network weights do not mean equal weights on distinct functions; frequencies already carry mass weights. If the training-induced function distribution is close to the static distribution under matched data, loss conditions, and output readouts, this corresponds to Solomonoff-style mixture prediction in a finite neural system. See [single training runs and mixture prediction]({{root}}ait-connections.html#deep-ensemble-prediction) for the formula, the distinction between probability averaging and hard voting, and references.

The 2026-12-08 addition is interpretive; **it does not add a deep-ensemble experiment to this record**. The table below still reports mean individual-network accuracy, not ensemble accuracy obtained by making decisions from averaged predictions.

## A clean ten-class comparison first

The training set contains 200 images per class, 2,000 in total. A two-layer CNN has 2,410 parameters. SMC starts independently from a layerwise Gaussian prior and targets mean training CE≤threshold, evaluating the full training set for each proposal. There is no SGD warm start, frozen feature extractor, HMC likelihood weighting, or extra hard-fit condition.

Two pools have 1,024 particles each; SGD and Adam each have 64 initializations. The table reports **mean individual-network accuracy**, not voting accuracy, on all 10,000 independent official test images.

| Training CE upper bound | SMC pool 0 | SMC pool 1 | SGD | Adam |
|---|---:|---:|---:|---:|
| 0.30 | 88.37% | 88.90% | 88.84% | 88.67% |
| 0.10 | 92.32% | 93.13% | 92.09% | 92.07% |
| 0.03 | 93.31% | 93.57% | 92.81% | 92.83% |
| 0.01 | 93.48% | 93.81% | 93.11% | 93.13% |

![Ten-class predictions and per-example noise diagnostics]({{assets}}figures/mnist.png)

Training saves the first crossing observed every ten steps; SMC samples the whole sublevel event. Actual CE distributions are not identical. Restricting to CE 0.0099–0.0100 barely changes SMC means, but retains only 5 SGD and 10 Adam seeds, not a full matched-loss comparison of all seeds.

At 0.01, mean per-image label-distribution TV between pools is 0.06686, similar to their differences from SGD. **Close mean accuracy neither establishes equal full distributions nor certifies volume accuracy.** Test accuracy rises slightly from 0.03 to 0.01 while test CE rises too; these metrics are not interchangeable.

## Incorrect labels are not simply unrepresentable

A separate paired comparison adds the same 500 images to the original 2,000, using true or assigned incorrect labels. Three paired initial states and matched within-optimizer data orders give:

| Method | Steps to total CE≤0.01, added true labels | Steps to the same bound, added wrong labels |
|---|---|---|
| Full-batch Adam | 85, 115, 99 | 4,276, >8,000, 7,155 |
| SGD, batch 250 | 920, 1,150, 980 | All >30,000 |

`>` is a budget-censored lower bound, not a measured completion step. An independent fit check finds weights with total CE=0.009819 and perfect classification of both the original 2,000 and the added 500 incorrect labels. The model can represent such a fit. Training time and sampling difficulty are not automatically the same complexity measure.

## Four 1,000-example comparisons: exploratory scope only

| Group | Training constraint |
|---|---|
| Base | 1,000 true-labeled images |
| Add true | Same base plus 50 fixed true-labeled images |
| Add wrong | Same base plus the same 50 images with assigned wrong labels |
| Drop true | Randomly remove 50 original true-labeled images: 950 true plus 50 wrong |

Each group uses its own mean CE≤0.1. Completed ordinary and strengthened budgets place wrong-label groups at higher estimated cost than true-label groups, **but budget increases still change the estimates substantially and consistency checks have not all passed**. We publish no absolute K or precise volume ratios here, nor a confirmed small deletion effect. Earlier unstable deep-tail estimates differing by thousands of bits are excluded from the public evidence.

Using the same mean CE bound across different sample counts does not ensure nested events. Deleting examples under this protocol is not a fixed-total-loss set-inclusion experiment. Marginal rule/noise cost also depends on the current dataset: a difficult example may carry a real pattern not yet sufficiently supported.

## Per-example CE is a useful diagnostic in the saved particles

Average each image's CE over particles, then rank images by that score. True/wrong-label identities are used only for retrospective evaluation:

| Strengthened run | Mean wrong-label CE / mean true-label CE | Noise-detection AUROC | Actual wrong labels among the 50 highest-CE images |
|---|---:|---:|---:|
| 1,000 true + 50 wrong | 12.0× | 0.980 | 35 |
| 950 true + 50 wrong | 11.0× | 0.979 | 34 |

High loss is a cheap candidate-noise signal that does not require a fresh add/remove sampling experiment per image. It is not a perfect classifier or a certified statistic of the exact conditional distribution; representativeness of the saved samples remains a limitation. Actual training interventions using loss filtering appear in [E40]({{root}}experiments/e40.html).

## Related work: joint compression and incremental sample cost {#conditional-code-cost}

**The question is not only how complex a dataset is, but how much more it costs to describe b after A is available.** This background dependence motivates comparing true and incorrect labels on the same added images.

In *Language Trees and Zipping* (2002), Benedetto, Caglioti, and Loreto compare texts through the extra compressed length when a short b follows a long A. Their relative-entropy estimate also subtracts the cost of b under its own language background B. [Part 2 of 3Blue1Brown's series](https://www.youtube.com/watch?v=GlYgs6v2YfU) prompted this discussion; the method is specified in [equation (1) of the original paper](https://arxiv.org/pdf/cond-mat/0108530#page=2).

Let C be actual compressed length in bits and $A\Vert b$ denote concatenation:

$$\Delta C(b\mid A)=C(A\Vert b)-C(A).$$

This approximates the cost of encoding b using A's coding model; **the increment itself is not KL divergence**. For a fixed-length block distribution $P_B$ and coding model $Q_A$, ideal probability coding gives:

$$\mathbb E_{b\sim P_B}[-\log_2 Q_A(b)]=H(P_B)+D_{\mathrm{KL}}(P_B\Vert Q_A).$$

These terms separate the source's own average cost from the mismatch penalty. Real gzip has finite windows, boundary overhead, and adaptation, so each file-size difference is not exact cross-entropy. Similarity clustering also does not independently establish historical linguistic ancestry.

### Connection to algorithmic mutual information

Universal prefix complexity satisfies:

$$K(A,b)-K(A)=K(b\mid A^*)+O(1).$$

Here $A^*$ is a shortest program for A; conditioning only on A generally requires logarithmic error terms. Algorithmic mutual information measures the saving from a joint rather than separate description:

$$I_{\mathrm{alg}}(A:b)=K(A)+K(b)-K(A,b)+O(1).$$

Conditional cost asks how much remains to be paid; mutual information asks how much is saved; KL asks how much extra is paid on average for a mismatched probability model. They are related, not interchangeable. Expectation relations between algorithmic and Shannon quantities must account for the distribution and its description cost. [Grünwald and Vitányi, Sections 2.3 and 3](https://arxiv.org/pdf/cs/0410002)

### What carries over to this experiment

Our measured quantity is Neural K under an architecture, prior, and loss constraint, not gzip length or universal K. For a normalized reference measure $\mu$, define $K_\mu(E)=-\log_2\mu(E)$. If adding a constraint really means taking an intersection, then, for positive relevant probabilities:

$$K_\mu(E_A\cap E_b)-K_\mu(E_A)=-\log_2\mu(E_b\mid E_A).$$

This is a conditional-probability identity following from the definition. **The current protocol fixes a mean CE bound separately in each group and does not automatically give this intersection.** The identity provides a precise conceptual reference, not certification of unstable K differences as conditional information.

Our interpretation is that labels consistent with an established pattern may reuse representations, while exceptions may require distinguishing inputs and remembering labels. The cost of the same labels can therefore depend on the background. This does not make every true label cheap or every wrong label expensive; high loss can also reveal a real pattern not yet learned. Joint compression is cited as prior context, not as proof of the neural-volume mechanism or a remedy for sampling error.

## Checks and scope

Saved predictions were recounted, convolutional forwards independently checked in NumPy, and result archives and completed-pool weight fingerprints verified. The 1,024 correlated particles are not 1,024 independent effective samples, and repeated pools do not prove global mixing. Raw images, weights, particles, and unstable volume tables are not included in the website package.

[Numerical tables]({{assets}}results.json) · [Source provenance]({{assets}}provenance.json) · [Selected source snapshots]({{assets}}sources.zip) · [E36 sampling/training comparisons]({{root}}experiments/e36.html)
