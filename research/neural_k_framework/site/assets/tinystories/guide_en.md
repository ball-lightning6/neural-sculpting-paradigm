# TinyStories data notes

Run `python check.py` here (Python 3.10 or later, standard library). It checks the sample digest and matches, then recomputes final test scores, prefix costs, token rank correlations and temperature summaries. No models or training corpus are included. It cannot rerun models, select steps again or independently measure predictive distributions. Optional: `python plot.py` redraws all four figures with Pillow and Microsoft YaHei or Noto Sans CJK.

## Test scores and prefixes

`performance.csv` retains five instances at each of 13 levels. The reference is the preselected SMC particle's measured full training CE. Each comparison uses the closest verified training update, without interpolation or selection on test results. An absolute difference at most 0.02 gives `matched=True`. SGD met this criterion in 10/13 cases and AdamW in 32/39. Other rows are for reference only. The figures use eight consecutive levels from 4.60 to 3.35, equally spaced, with all 32 pairs matched. Numeric model names are AdamW training seeds. The performance figure averages each metric over three seeds, not ensemble predictions.

- CE is in nats per token. The test set has 512 stories and 122,549 targets. The mean absolute test CE gap between SMC and SGD across eight levels was 0.00571, with a maximum of 0.00816. All three methods showed falling test CE and rising costs for swapped prefixes.
- `gain = swapped - correct`: cyclically replace the first 64 tokens with another story's opening and score the original tokens 65 to 96. This measures reliance on context, not plot comprehension.
- `stories_335.csv` gives negative log likelihood sums and top-choice hits per story. Divide column sums by total targets for test CE and Top-1 accuracy. SMC and SGD each had lower CE on 256 stories. Their top choices agreed only 51.46% of the time. The recorded summaries `agree_smc` and `js_smc` give top-choice agreement and mean JS divergence (nats) against SMC on identical true prefixes.

SMC follows one annealing path. Its `step` denotes stage and `index` the preselected slot. All 16 particles at each level have one ancestor. Neither levels nor particles are independent replicates. The 3.35 snapshot marks the first crossing by the pool's weighted mean training CE (3.34969). Particle 6 measured 3.35099. This is not sampling conditional on the hard event CE ≤ 3.35. SGD was added post hoc and shares initialization and batch order with the main AdamW run. Similar scores establish neither predictive nor weight distribution equivalence.

## Token lengths

`token_ranks.csv` aligns row-norm ranks of the shared input and output embeddings by token ID. It covers 1,205 non-special tokens seen as training targets, ranked in ascending order with average ranks for ties. `code` is the level times 100. For SMC versus each comparison, `token_bands.csv` gives Spearman correlation, partial correlation after projecting out frequency rank, and correlation of within-band percentiles.

Training frequency midranks define 30 bands without splitting ties. Within each band and model, compute (length rank − 0.5) / band size, then pool and compute Pearson correlation. At 3.35 the three SMC versus SGD values are 0.945, 0.822 and 0.730. Both scatterplot comparisons use seed 20261224. Banding cannot remove all frequency effects or establish agreement in direction or meaning.

## Continuations and temperature

`samples.json` follows the original page order from 3.35 to 7.00. It contains 13 levels × 5 instances × 5 temperatures × 3 decoding seeds × 6 prompts = 5,850 continuations. The offline page's JSON data block was checked against every archived temperature output and, at 0.8, also against the original single-temperature page. Whitespace, empty strings and fragments are preserved. Decoding used top-k 40 and at most 128 new tokens. Prompt indices start at 0. `gap` is the absolute training CE difference and `over` flags a missed tolerance.

Each row of `ratings.csv` is one blinded group with one-based prompt numbers and ranks by temperature (1 is best). Only SMC, SGD and the main AdamW run at 3.35 were included. Three model judges each rated 18 disjoint groups, once per group, using the first 60 whitespace-delimited words. In `temperature.csv`, the repeat rate counts trigram occurrences beyond the first within each text, summed and divided by all trigrams. Temperature 0.4 ranked best on average but had 14.50% repeats versus 1.88% at 0.8. This was a post hoc reading of short passages, not human evaluation or a test of whole-story quality.
