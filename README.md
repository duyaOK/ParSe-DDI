# ParSe-DDI

## Overview

ParSe-DDI predicts drug–drug interactions from molecular graphs and pharmacological profiles. This repository covers the main experiments on Ryu-DDI, DrugBank-2025 and TWOSIDES.

## Installation

Use Python 3.10. Run these commands from the repository root. The CPU example uses synthetic data for all three datasets.

    python -m pip install -r requirements.txt
    python -m examples.smoke

## Data preparation

Obtain the authorized inputs listed in [data/README.md](data/README.md). Keep the frozen splits and label order. Build profiles once, then fit TF-IDF and SVD on training drugs separately for each dataset and split.

    python -m parse_ddi.profiles /path/to/authorized.xml
    python -m parse_ddi.prepare ryu_ddi S0
    python -m parse_ddi.prepare drugbank2025 S0
    python -m parse_ddi.prepare twosides S0

## Training

Use S0, S1 or S2 and seeds 33, 42 and 49. Add `--device cuda:0` for GPU execution.

    python train.py --dataset ryu_ddi --setting S0 --seed 33
    python train.py --dataset drugbank2025 --setting S0 --seed 33
    python train.py --dataset twosides --setting S0 --seed 33

## Evaluation

    python evaluate.py --dataset ryu_ddi --setting S0 --checkpoint outputs/ryu_ddi/S0/33/best.pt
    python evaluate.py --dataset drugbank2025 --setting S0 --checkpoint outputs/drugbank2025/S0/33/best.pt
    python evaluate.py --dataset twosides --setting S0 --checkpoint outputs/twosides/S0/33/best.pt

Multiclass runs select by validation accuracy and report test accuracy, Cohen’s kappa and macro-F1. TWOSIDES selects by validation micro-AP and reports relation-wise macro accuracy, ROC-AUC, trapezoidal AUPR and AP on supervised entries. Report the mean and sample standard deviation over seeds.

## Citation

ParSe-DDI: Partner-Aware Semantic-Guided Representation Adaptation for Drug–Drug Interaction Prediction. Manuscript in preparation.
