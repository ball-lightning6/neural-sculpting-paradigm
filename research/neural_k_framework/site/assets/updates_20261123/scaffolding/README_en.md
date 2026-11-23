# Intermediate supervision accelerates an already learnable task {#rule110-intermediate}

Earlier long-Mod3 examples could suggest that scaffolding only rescues tasks that direct training cannot solve. Here the baseline is already learnable by an ordinary MLP: **predict the state of a 30-bit ring after six steps of standard Rule110. The auxiliary group also predicts step 3 during training; no intermediate answer is supplied at test time.**

Both groups see the same 65,536 training inputs and share paired initial states and batch sequences. Both have the same auxiliary head, but its loss coefficient is zero in the direct group. Main-task BCE keeps coefficient 1; the auxiliary group adds intermediate BCE with coefficient 1. The number of inputs is unchanged, but supervision increases.

## All three paired initializations learn earlier

| Initialization | Direct: first validation accuracy≥90% | Intermediate supervision | Updates saved |
|---|---:|---:|---:|
| 0 | 3,600 | 3,100 | 500 |
| 1 | 3,800 | 3,200 | 600 |
| 2 | 3,400 | 3,100 | 300 |

Accuracy requires all 30 bits correct. Evaluations occur every 100 updates. The reduction is about 9–16%; requiring three consecutive evaluations above 90% preserves the direction.

![Full trajectories with and without intermediate supervision]({{assets}}figures/scaffolding.png)

At the fixed 6,000-update endpoint, mean exact accuracy on 8,192 independent test inputs is **99.3327% for direct training and 99.7965% with the hint**. Direct learning succeeds too; the finding is not that the task is impossible without a hint.

## What this separates

**Direct learnability does not make intermediate information useless, and similar eventual performance does not imply similar learning dynamics.** Scaffolding can help beyond obviously unsuccessful optimization settings. The experiment supports distinguishing the task's requirements from the difficulty of learning it.

It does not prove complete independence. Auxiliary labels change constraints, gradients, and candidate preferences. This experiment measures no Neural K and includes no unrelated-label auxiliary control, so it does not show that complexity remains unchanged or identify a unique mechanism.

## Protocol and retained fluctuations

A three-hidden-layer, 512-wide GELU/LayerNorm MLP has 575,036 parameters. AdamW uses no weight decay and batch 256. The 2,048 validation and 8,192 test inputs are disjoint from training. Three initializations share one dataset.

At lr=0.001 in the first run, the auxiliary group's validation accuracy is 91.23% versus 78.97% at step 2,000, but falls to 78.16% versus 88.10% at step 3,000. Both groups were therefore rerun from paired initializations at lr=0.0005 for 6,000 steps. That run produces the table above and still has temporary regressions, retained in the full plot. Fewer updates are not a measured single-model wall-clock speedup.

Independent Boolean-label, paired-initialization, gradient, and test-output checks passed. [Numbers and provenance]({{assets}}results.json) · [Source snapshots]({{assets}}sources.zip) · [Earlier Mod3 sample-efficiency evidence]({{root}}update-scaffolding.html)
