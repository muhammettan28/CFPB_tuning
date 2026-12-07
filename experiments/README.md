# Experiment records

- `gpu_revision_v1/`: main study with overlap-screened fitting data; 500 narrative characters and a 512-token ceiling for the principal neural comparison. Separate long-input and serial-latency conditions retain their own subdirectories.
- `classifier_study_v2/`: matched-budget learning curves at 1k/5k/10k/25k, three 10k training selections and longer-input sparse/encoder comparisons. Training budgets exclude the common 2,000 labelled validation records. Predictions, validation searches and run metadata are retained for CPU verification.
- `ref14_encoder_v1/`: separately declared BERT/RoBERTa parameter sensitivity from reference [14], not the main baseline or an exact replication.
- `tfidf_revision_v1/`: validation search and fixed-seed checks at both the matched 10,000-row and full retained 120,502-row training budgets.
- `cpu_costs_v1/`: four-thread CPU inference timings for sparse/encoder baselines on the fixed 100-record cohort, selected sparse fit times, source hashes and environment; accuracy results from the main GPU protocol are preserved.
- `provenance/`: execution-time source snapshots for verifying recorded code hashes. Use maintained entry points under `scripts/revision/`.

Per-run metadata, actual fitting selections, validation and final predictions,
metrics, completion records, configurations and available trainer histories are
versioned. Neural weights/optimizer states and prediction memoisation databases
are retained locally but excluded from Git. Final analyses and uncertainty are
under `analysis/`; see the root README for the CPU verification commands.
