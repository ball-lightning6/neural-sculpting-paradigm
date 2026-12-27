# Rule variants: verification guide

Run `python check.py` in the extracted directory (Python 3.9 or later, standard library only). The script reads both CSVs beside it, prints means by sample size, paired directions, training shortfalls and follow-up results, then prints `OK` if the checks pass. With NumPy installed, `python check.py --inputs` also regenerates the main inputs, replacement tables and common unseen sets from the seeds. No model, network connection or GPU is needed.

## Main runs: runs.csv

Each row represents one training run. `task` is the base task and `variant` the actual rule. r30 and r110 are cellular automata on a ring, add is binary addition, rain is rainwater by column, and lights is Lights Out. r110x2 and r110x3 mean two and three successive steps. rain_ca applies rainwater then one step of Rule 110; ca_rain reverses the order.

- `seed`, `n`, `steps`: paired seed, training size and update count. Pair only within task, size and seed.
- `positions`, `values`: one-based input positions and corresponding constants, with the board flattened row by row. Only the first `k` entries apply, and only when computing labels.
- `train_ok`, `raw_ok`, `novel_ok`: exact matches out of `n`, 65,536 and `novel`, respectively. The last set excludes test cases matching the largest training set after all 10 designated positions are removed.
- `bits_ok`, `majority_ok`: correct bits on the common unseen set for the model and the per-bit training majority guess. Divide by `novel` times output width (16 for addition, 25 for the board, 30 otherwise). Compute rates per run, then average equally across seeds.
- `*_hash`: SHA-256 fingerprints of training, validation and test inputs, unseen mask, initialization and batch order for checking pair consistency. Optional regeneration recomputes only the first four.

## Post hoc follow-up: lights.csv

Each row compares two models on the same cases. Training size is 6,144 and row 4, column 1 counts as 0. The `sample` is the original common unseen set (novel), full original test set (raw) or new cases (fresh). `count` gives the sample size; `original` and `fixed` count wrong boards and `both` counts shared errors. The two-sided exact McNemar test subtracts shared errors from each side. `direct_*` counts boards with an error in at least one of the three directly affected cells; `cell34_*` counts errors at row 3, column 4.

These integer counts come from individual run records. The script does not regenerate predictions. Evaluating a pair repeatedly does not add training seeds.
