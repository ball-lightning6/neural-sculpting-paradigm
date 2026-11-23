# Source snapshots and verification scope

Selected files retain their original repository-relative paths and historical implementations. SHA256 values appear in provenance.json in the evidence package. These are inspectable source snapshots, not a one-command environment containing every dependency, dataset, and checkpoint.

Full experiments depend on shared repository modules, the specified PyTorch environment, original data splits, or saved checkpoints. MNIST is publicly available, but a new random split is not a pointwise reproduction of the original protocol. SMC particles, weights, and large result archives are excluded. Redrawing summary figures is not rerunning sampling.

The standalone recompute_seed_baseline.py reads the specified old result ZIP and exactly recomputes expected per-image disagreement over equal SGD splits without gradient training. Other analysis scripts generally require their corresponding raw run directories.

Publication does not resume stopped jobs or change GPU power, thermal protection, or sampling settings. Interpret numerical evidence within the scope stated in the bilingual accounts.
