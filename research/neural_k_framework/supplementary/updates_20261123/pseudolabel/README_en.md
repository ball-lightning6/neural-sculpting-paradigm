# E40: can self-predictions help learning, and which pseudo-labels should be masked?

**Adding no independent true labels does not imply that continued training must have unchanged performance.** In a data-limited Rule30 task, repeated self-labeling improves generalization; masking selected high-loss pseudo-labels improves it further.

The experiment did not begin as a separate theory of generalization. Its direct question was: **does adding the model's own predictions to its training set improve subsequent training?** The initial conjecture was that no new information should imply no average improvement. Gains in the paired experiment revise that inference: adding no independent true labels does not leave the use of existing information, training constraints, or optimization unchanged.

The task maps a 30-bit periodic initial state to one Rule30 step. A three-hidden-layer, 128-wide GELU/LayerNorm MLP has 41,630 parameters. AdamW uses lr=0.001, weight decay=0, and batch 256, with no amplitude regularizer.

## First: self-training near successful generalization

There are 848 original true-labeled examples, four datasets and four initializations per dataset, giving 16 parent models. After 40,000 updates, training classification is perfect and mean blind-test exact accuracy is 94.49%. Each subsequent round adds 2,048 hard predictions, frozen and accumulated, for five rounds of 10,000 updates each in both branches.

| Final branch | Independent blind-test 30-bit exact accuracy |
|---|---:|
| Continue on original true labels only | 95.2608% |
| Accumulate self-generated pseudo-labels | 98.5315% |

All 16 pairs improve. This is a finite-budget self-training gain, not an infinite-time limit or evidence that new facts arise without information. Input coverage, supervision weights, confidence, and optimization trajectories change.

## Second: four methods from a weaker starting point

The original dataset is reduced to 784 examples, selected by a separate pilot. Formal parents train for 60,000 updates and start at about 60.56% blind-test exact accuracy. Each model and its Adam state are copied into four branches, again four datasets times four initializations.

Each round supplies the same 2,048 new inputs, with each pseudo-label branch generating its own current labels. The filtering branch trains jointly for 5,000 updates, masks the highest-BCE 20% of the current batch's 61,440 output bits, then trains for another 5,000 updates. The random branch masks the same number at the same point. After five rounds, all branches continue for another 20,000 updates, reaching 130,000 total updates.

**Masking applies to pseudo-label bits, not whole examples. Original true labels are never removed or changed.** New-example truths are used only after selection for retrospective evaluation, not ranking or correction.

| Method | Blind-test 30-bit exact accuracy | Blind-test bit accuracy |
|---|---:|---:|
| Continue on true labels only | 61.4893% | 97.88690% |
| Accumulate self-generated labels | 67.9106% | 98.28318% |
| Mask highest-loss 20% | **90.2149%** | **99.61703%** |
| Randomly mask 20% | 69.4456% | 98.38737% |

![Five rounds and the shared final continuation]({{assets}}figures/pseudolabel.png)

Loss filtering gains 22.30 percentage points over ordinary pseudo-labeling and 20.77 over random masking, improving all 16 pairs in both comparisons. Ordinary pseudo-labeling improves 15/16 pairs versus continued true-label training. The random control shows that fewer pseudo-label targets or greater relative true-label weight does not explain the full gain.

## How many incorrect labels are identified?

Masking 20% of bits removes about 87–93% of wrong labels in each round. Wrong labels are initially rare, however: **only about 2.4–9.5% of masked bits are actually wrong; most removed pseudo-label bits are correct.** This is deliberately aggressive filtering, not perfect identification.

The earlier 848-example diagnostic also finds wrong pseudo-labels that become confidently memorized. There is no guarantee that wrong labels retain low confidence. This protocol ranks relative loss against frozen pseudo-labels after a period of joint training and assesses the benefit on an independent blind test.

## What follows

One possible mechanism is that the initial data already contain substantial information about the true rule, so most predicted bits on new inputs are correct. Reusing them as fixed targets broadens input coverage and reinforces correct predictions that were previously uncertain; these benefits may outweigh the harm from some wrong labels. This remains a mechanism hypothesis, not an isolation of each contributing factor or a guarantee that self-training works from arbitrarily weak starting points.

The subsequent amplitude-based filtering follows the [rule-versus-noise diagnostic in E39]({{root}}experiments/e39.html): identify added targets that remain relatively inconsistent with what has been learned, then test masking them. The implemented score is relative BCE against frozen pseudo-labels, not the absolute logit magnitude. Whereas MNIST primarily supplies a diagnostic observation, this experiment uses the signal as a training intervention and includes a random-masking control.

This is a closed-loop training technique without additional true labels. It changes how existing information is used; it neither replaces genuine new data nor establishes universal improvement. High loss may indicate noise or a difficult real pattern. Protecting the original trusted supervision is an important condition of this protocol.

Later branches generate different labels, so the experiment compares complete self-training procedures, not filtering under a single fixed teacher. Update counts match, but computation is not strictly equal. The 16 initializations belong to four datasets, not 16 independent dataset repetitions.

The new 32,768-input blind test is disjoint from inputs used in the preceding experiment, and all stages are scored after training completes. True-label protection, masks, teacher predictions, and endpoint predictions passed independent checks. [Tables]({{assets}}results.json) · [Provenance]({{assets}}provenance.json) · [Source snapshots]({{assets}}sources.zip) · [MNIST loss diagnostics]({{root}}experiments/e39.html)
