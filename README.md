# Pathology Agents Don't Always Describe What They See: Option Leakage in Two-Stage Diagnostic Processes

Code and outputs for measuring option leakage in two-stage (image model → decision model) pathology agents (under review at MIDL 2027).

## Install

```bash
conda env create -f environment.yml && conda activate option-leakage
```

## Data

Download the five datasets into `$DATA_ROOT`, using the folder names in `configs/datasets.yaml`:

- [UniToPatho](https://doi.org/10.21227/9fsv-tm25)
- [SICAPv2](https://doi.org/10.17632/9xxm58dvs3.2)
- [LungHist700](https://doi.org/10.6084/m9.figshare.25459174)
- [CRC-HGD v4](https://doi.org/10.17632/yfp5sfj47m.4)
- [Databiox v2](https://doi.org/10.17632/w7jjcx7gj6.2)

`data/splits/` lists the images used in the paper. To build them from the downloaded datasets:

```bash
export DATA_ROOT=/path/to/datasets
python src/core/confirm_prep.py      # UniToPatho-test, SICAPv2-test
python src/core/v2_prep_d3.py        # SICAPv2-train
python src/core/v3_prep.py n1 n4     # UniToPatho-train, LungHist700
python src/core/v4_prep.py n5 n6     # CRC-HGD, Databiox
```

## Reproduce the tables from the released outputs

```bash
python scripts/download_outputs.py     # per-image outputs of the dev sets -> outputs/
python scripts/10_compute_pull.py
python scripts/11_compute_accuracy.py
python scripts/12_bootstrap.py         # SE and p values, compared with outputs/se_pvalues/
python scripts/20_make_tables.py       # -> tables/
```

Per-image outputs for the test sets (CRC-HGD, Databiox) are not released because of the datasets' license (CC BY-NC-ND 4.0), so `12_bootstrap.py` recomputes only the rows of the development sets; aggregate test results are in `outputs/analysis/`.

## Rerun the models

Models and revisions are in `configs/models.yaml`, prompts in `configs/prompts/`.
Requires torch 2.5.1 with CUDA (Qwen3-VL-32B: torch 2.6.0, transformers 4.57.1). We used one A100 80GB (two for Qwen2.5-VL-72B).

```bash
python scripts/01_run_image_model.py    --experiment more-dev-sets --dataset lunghist700 --out runs/
python scripts/02_run_decision_model.py --experiment more-dev-sets --dataset lunghist700 --out runs/
python scripts/03_run_evaluator.py      --experiment evaluator --out runs/
python scripts/04_run_cdc.py            --experiment cdc --dataset lunghist700 --out runs/
```

Each experiment runs all designs of one preregistration together: `more-dev-sets` runs the option-aware agent, the image-description agent and fixed sub-questions on UniToPatho-train and LungHist700, `evaluator` re-scores the agent's evidence in `runs/` with Qwen3-4B and OLMo-2-7B, and `cdc` runs calibrated direct classification. `--help` lists all experiments and datasets. These scripts call the code used for the paper; in this release they were checked with a dry run only.

## Preregistration

The files in `preregistration/` are the frozen originals; only local file paths have been removed.
