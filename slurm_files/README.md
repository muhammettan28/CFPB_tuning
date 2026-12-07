# TRUBA execution scripts

These SLURM files support the configuration-screening and auxiliary experiments
recorded in `experiment_archive/`. They use the full-text-grouped allocation in
`dataset/splits/`. Their results are separate from the overlap-screened primary
comparison and the training-budget/input-length study documented in
[`docs/REPRODUCIBILITY.md`](../docs/REPRODUCIBILITY.md).

## Recorded environment

The TRUBA jobs use Tesla V100-SXM2-16GB nodes in the `akya-cuda` partition.
The recorded environment is Python 3.10.20, PyTorch 2.7.1+cu118 and bitsandbytes
0.46.1, with NVIDIA driver 565.57.01. Package versions are retained in
`experiment_archive/environment/environment.freeze.txt`. The requirements and
setup entry point are `requirements-truba.txt` and `scripts/setup_truba_env.sh`.

The scripts contain the recorded project path `/arf/scratch/muhtan/ccc` and
request ten CPU cores and one GPU. A separate execution checkout needs the data,
base-model snapshots and empty output directories at the paths used by each job.
The SLURM scheduler must be able to create the configured log directory before
starting a job.

## Environment and model preparation

On the configured TRUBA checkout:

```bash
cd /arf/scratch/muhtan/ccc
mkdir -p logs outputs hf_models
bash scripts/setup_truba_env.sh
sbatch slurm_files/gpu_environment_check.slurm
```

The setup creates a Conda environment under `.conda-env/`. Model training uses
Hugging Face weights, rather than Ollama GGUF inference files. The recorded
base-model directories are `hf_models/Qwen3-8B/` and
`hf_models/Llama-3.1-8B-Instruct/`. Downloading Llama requires access granted by
the model provider.

```bash
.conda-env/bin/python scripts/download_hf_model.py \
  --model Qwen/Qwen3-8B --destination hf_models/Qwen3-8B
.conda-env/bin/python scripts/download_hf_model.py \
  --model meta-llama/Llama-3.1-8B-Instruct \
  --destination hf_models/Llama-3.1-8B-Instruct
```

A current download is a separate execution artifact. It does not recover a
missing immutable identity for an archived fit.

## Job catalogue

| Job file | Purpose |
| --- | --- |
| `gpu_environment_check.slurm` | CUDA, compiler and package diagnostics |
| `qwen3_8b_qlora_smoke.slurm` | Small fitting/inference execution check |
| `qwen3_8b_qlora_pilot.slurm` | One-epoch natural-sampling Qwen pilot |
| `qwen3_8b_validation_baseline.slurm` | Zero-shot Qwen validation predictions |
| `qwen3_8b_balanced_search.slurm` | Balanced-sampling learning-rate/rank conditions |
| `qwen3_8b_second_stage_2epoch.slurm` | Two-epoch natural/balanced conditions |
| `qwen3_8b_seed_stability.slurm` | Qwen optimisation-seed refits |
| `qwen3_8b_final_evaluation.slurm` | Qwen internal-test predictions |
| `qwen3_8b_legacy_final_evaluation.slurm` | Qwen source-related benchmark views |
| `llama31_8b_fixed_protocol_train.slurm` | Llama fixed-configuration refits |
| `llama31_8b_final_internal.slurm` | Llama internal-test predictions |
| `llama31_8b_final_legacy.slurm` | Llama source-related benchmark views |
| `encoder_10k_len512_baselines.slurm` | Auxiliary encoder baseline execution |

Inspect the fitting and evaluation arguments in the selected script before
submitting it with `sbatch`. Training and inference use distinct output paths.
Do not run jobs against retained experiment outputs.

## Recorded outputs and interpretation

Per-run outputs include selection manifests, configuration and environment
metadata, validation predictions, training histories and available model/tokenizer
identities. The archive also contains prediction summaries generated with
`scripts/summarize_search.py` and `scripts/summarize_final_evaluation.py`.

Validation scores support configuration selection; they are not test estimates.
Auxiliary fits and screening have the provenance and input-overlap limitations
documented in the supplementary analysis. Their different fitting allocations,
model identities and execution settings prevent attributing score differences
from the primary comparison solely to one design choice. Use the primary
saved-prediction verification commands in the root README for the reported
main comparison.
