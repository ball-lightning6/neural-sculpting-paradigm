# Fix a few bits or add a step? Generalization within the same task

Give a network 768 random 30-bit strings and ask it to predict one step of Rule 30. With the original rule, it gets the entire output right on **20.31%** of new examples. Treat 5 positions as constants when computing the answers, and that rises to **98.59%**. The network still sees the same 768 full inputs. Nobody tells it which bits to ignore.

[Fixing input bits](#restriction) · [The one reversal](#recheck) · [Composing rules](#composition) · [Limits](#limits) · [Checking the data](#checks)

## From small networks to within-task comparisons {#design}

The early [small-network experiment E23](experiments/e23.html) could enumerate all 256 possible 8-bit inputs. It measured and froze a parameter-volume score for each full rule, then asked how many examples it took to recover that rule on independent random training sets. For parity on 1 through 4 bits, the sample counts at 50% recovery were 24, 64, 96 and 160. Across rule families, the score measured at shallow loss sometimes got the order wrong.

At 30 bits, it is hard to tell from the descriptions alone whether binary addition or trapping rainwater should be harder. We can still make a directional prediction: **Within one task, what happens to learning from limited data when the answer depends on fewer bits, or when it takes an extra step to compute?** The first change reduces the information the answer can depend on. The second often requires learning more intermediate relationships together, unless the operations cancel. Frequent reversals across sample sizes would count against these intuitions.

| Base task | From input to answer | Training examples, low / middle / high |
|---|---|---:|
| Rule 30 | Update a ring of 30 bits simultaneously, using each bit and its two neighbors | 512 / 768 / 1,024 |
| Rule 110 | Same ring of 30 bits, different local update table | 384 / 640 / 1,536 |
| Binary addition | Add two unsigned 15-bit numbers; return 16 bits including the carry | 2,048 / 4,096 / 8,192 |
| Rainwater | Read 3 bits per column height; return water depth at each of 10 columns, 30 bits in all | 8,192 / 16,384 / 49,152 |
| Lights Out | On a 5×5 board each press toggles only orthogonal neighbors, not itself; no wraparound | 2,048 / 3,584 / 6,144 |

Each task has 4 settings for the number of fixed bits. Another 4 variants compose rules and reuse the original controls. That makes $5\times4+4=24$ variants, each at 3 sample sizes with 3 paired seeds (231, 437, 659): **216 main training runs**. A separate seed, 941, served to choose sample sizes using base-task validation results. Test scores played no role in choosing sizes or checkpoints.

Within a task, sample size and seed, the variants share raw inputs, initial weights, batch order and update budget. Each run resets the model and optimizer. Smaller training sets are prefixes of larger ones. Changing the seed changes the examples, initialization, order, fixed positions and constants together. The 9 paired observations per task are not 9 independent seeds.

## Fixing bits only when generating labels {#restriction}

For each seed, randomly order 10 distinct positions and assign each a random 0 or 1. Use the first 0, 1, 5 or 10 entries **only when computing labels**. For example, if position 5 counts as 1, the model still sees both 0 and 1 there, but flipping that bit no longer changes the answer.

**What counts as unseen?** After deduplication the raw training, validation (4,096) and test (65,536) inputs are disjoint. But strings differing only at overridden positions represent the same effective problem. For each task and seed, drop the designated 10 bits from both the largest training set and the test set. Exclude any test case whose remaining bits match a training case. All sizes and variants in that group use the same remaining 54,269 to 65,485 cases. Different cases may still share an answer, and the filter does not guarantee independence between cases.

![Exact match at three sample sizes per task. Each row runs from the original to 10 fixed bits. Darker cells indicate higher accuracy.](assets/rule_restrictions/restriction_en.png)

Each cell is a percentage averaged equally over 3 seeds. **Exact match** requires every output bit to be correct. Read across a row to see the effect of changing the rule, or down within a task to see the effect of adding data. For rainwater, fixing 5 bits gives 88.59% with 16,384 examples. The original reaches only 43.57% there and rises to 94.38% at 49,152.

The table counts directions by comparing unrounded scores at the same seed and sample size. Each cell reads **higher / tied / lower**.

| Task | 0 → 1 bit | 1 → 5 bits | 5 → 10 bits |
|---|---:|---:|---:|
| Rule 30 | 9 / 0 / 0 | 9 / 0 / 0 | 9 / 0 / 0 |
| Rule 110 | 6 / 3 / 0 | 6 / 3 / 0 | 6 / 3 / 0 |
| Binary addition | 9 / 0 / 0 | 9 / 0 / 0 | 9 / 0 / 0 |
| Rainwater | 9 / 0 / 0 | 9 / 0 / 0 | 9 / 0 / 0 |
| Lights Out | 8 / 0 / 1 | 7 / 2 / 0 | 4 / 5 / 0 |

Across $5\times3\times3\times3=135$ adjacent comparisons, **118 improved, 16 tied and 1 declined**. Both models were perfect in every tie. Unfiltered exact match and filtered bit accuracy give the same direction counts.

Fixing bits can also make some answers easier to guess. Let $b$ be test bit accuracy when each output bit always takes its training majority value, and $a$ the model's bit accuracy. The fraction of baseline errors eliminated, $(a-b)/(1-b)$, gives the same direction counts. These are different readings of the same predictions, not independent pieces of evidence.

## The one reversal: new examples or new training runs? {#recheck}

Lights Out, 6,144 examples, seed 659. Counting row 4, column 1 as 0 reduced whole-board accuracy from 99.9797% to 99.9595%, a drop of about 0.0203 percentage points. We selected this case after looking at the 135 comparisons. Follow-up results do not enter the main table.

**Keep the training seed and change the test examples.** Repeating the first 2,048 updates reproduced the original record. In each row the two models see the same inputs and are scored against their respective rules. Fresh inputs are disjoint from the original training, validation and test inputs and pass the same unseen filter. The table counts wrong boards, so lower is better.

| Test sample | Updates | Original errors | Errors with 1 fixed bit | Both wrong |
|---|---:|---:|---:|---:|
| Original common unseen set, 54,274 | 2,048 | 11 | 22 | 0 |
| Original full test set, 65,536 | 2,048 | 12 | 31 | 0 |
| Fresh cases, 1,000,000 | 2,048 | 234 | 554 | 0 |
| Same fresh cases, continued training | 4,096 | 13 | 45 | 0 |

The first two rows overlap. The two-sided exact McNemar test gives $p=0.0801$ on the original common unseen set and $p\approx9.55\times10^{-31}$ on the million fresh cases. This supports a small difference for **this pair of models**. Further training narrowed the gap from 0.032 to 0.0032 percentage points. The test applies only to this pair and sampling scheme, without adjustment for the original 135 comparisons.

Fixing that square directly changed the rules at (3,1), (4,2) and (5,1), yet both models got all three right on every fresh case at 2,048 updates. At (3,4), where the rule was unchanged, errors rose from 23 to 303. Cell errors cannot simply be added to board errors. The counts locate a difference but do not identify its cause inside the network.

**Keep the position and value and change the training seed.** Each pair used a million fresh cases after 2,048 updates. A dot marks the original result and the arrow points to the result with 1 fixed bit. Left means fewer errors.

![Errors rose from 234 to 554 for seed 659 and fell for all five new pairs with seeds 1701 through 1705.](assets/rule_restrictions/lights_en.png)

Across the 5 new pairs, mean errors fell from 496.2 to 142.8. None reproduced the reversal; the two-sided sign test gives $p=0.0625$. A million more test cases can resolve a difference between two models, but cannot replace independent training runs.

## Composing rules with only the final answer {#composition}

Here we fix no bits and add no network layers. The first experiment applies Rule 110 for 1, 2 or 3 steps. The second adds one Rule 110 step before or after rainwater. The network sees only the starting input and final answer. We compare each rainwater composition with the original, without ranking the two in advance. Cells show **exact match / bit accuracy (%)**, averaged equally over 3 seeds.

| Training examples | Rule 110, one step | Two steps | Three steps |
|---:|---:|---:|---:|
| 384 | 0.78 / 83.23 | 0.00051 / 59.12 | 0.00 / 54.37 |
| 640 | 63.82 / 98.41 | 0.00 / 63.64 | 0.00 / 55.60 |
| 1,536 | 100.00 / 100.00 | 0.22 / 80.31 | 0.00 / 58.84 |

From one step to two, exact match fell in all 9 pairs. From two to three, it fell in 4 and tied at zero in 5, while bit accuracy fell in all 9. Zero exact matches can hide substantial differences. Every run here achieved perfect training exact match.

| Training examples | Rainwater | Rainwater → Rule 110 | Rule 110 → Rainwater |
|---:|---:|---:|---:|
| 8,192 | 17.02 / 92.00 | 6.15 / 88.50 | 13.70 / 89.62 |
| 16,384 | 43.57 / 95.88 | 22.89 / 93.33 | 38.08 / 94.27 |
| 49,152 | 94.38 / 99.75 | 86.21 / 99.39 | 81.64 / 98.91 |

For each composition, exact match and bit accuracy were lower than the original in all 9 pairs. But when rainwater came first, the fraction of majority-guess errors eliminated fell in only 5 pairs and rose in 4. Changing the output distribution also changes the baseline.

**The largest training set was not fully fitted.** In seed order 231, 437, 659, training exact match was 94.95%, 98.35%, 99.17% for rainwater followed by Rule 110 and 97.03%, 96.96%, 95.41% in reverse order. These include all 5 runs below 99% out of 216. The compositions proved harder to learn under this budget; the gap cannot be attributed entirely to generalization.

## When can these predictions fail? {#limits}

**Fixing input bits is useful, but architecture matters.** A CNN without positional information that is strictly equivariant to cyclic shifts can implement the original Rule 30 with shared local convolutions. Now force bit 5 to count as 1. The all-zero string is unchanged by any shift, but its new output has ones only at positions 4, 5 and 6. An equivariant network must return a shift-invariant answer on this input, so it cannot implement the new rule exactly.

**Representability does not guarantee easy learning.** In an ordinary fully connected MLP with biases and first layer $Wx+b$, fixing input $j$ to $c$ only requires zeroing column $j$ and adding the original $cW_{:j}$ to the bias. The minimum network size for exact representation cannot increase. This does not guarantee easier generalization from finite data.

For example, do an easy task $A$ unless the first 10 bits are all 1, in which case do a difficult task $B$ on the remaining bits. With independent uniform inputs, the hard branch occurs only $1/1024$ of the time. Fixing the first 10 bits to 1 forces every example down that branch. Even if representation size does not increase, relying on the easy branch no longer yields high accuracy.

**A few extra steps that do not cancel often make a task harder.** Both experiments above support this direction, but counting steps alone can mislead. Take $T(A,B)=(A,A\oplus B)$, where $\oplus$ denotes XOR. Applying it twice gives $T(T(A,B))=(A,B)$, the identity map.

This study observes final-step generalization at only three sample sizes. It does not remeasure parameter volume, locate a precise critical point or establish grokking over time, where memorization precedes generalization. One counterexample rules out “always easier.” Learning how often the comparison works will require other tasks, architectures and sampling schemes.

We suggest an empirical yardstick: **for closely related tasks under a fixed architecture and training protocol, the number of examples needed for a given level of generalization can reflect the relative difficulty of implementing the rules in that network.** Fixing input bits is applicable to many tasks where we can modify the label generator. The consistency observed here is evidence for this comparison, not a ranking of all rules.

## Training and verification {#checks}

The fully connected MLP has 3 hidden layers of width 256, GELU, LayerNorm and no dropout. Training used FP32 with TF32 disabled, AdamW with learning rate 0.001 and zero weight decay, and BCE averaged over all output bits. Batches of 512 span shuffled epochs. Rainwater and its compositions received 4,096 updates; all others received 2,048. Within each task we fixed the number of updates, not epochs. The final evaluation covered the full training and test sets.

Place the [main counts](assets/rule_restrictions/runs.csv), [follow-up counts](assets/rule_restrictions/lights.csv) and [verification script](assets/rule_restrictions/check.py) in one directory. Run `python check.py` with the standard library alone. With NumPy installed, `python check.py --inputs` also rebuilds the inputs and verifies the unseen sets. The script checks records and statistics; it does not retrain networks or regenerate predictions from weights.

Related reading: [MDL and sample size](post-upload-mdl.html) · [TinyStories](tinystories.html) · [Interpretability](interpretability.html)
