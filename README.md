# Semi-Supervised Learning Driven Graph Neural Network for Few-Shot Fault Diagnosis

This project implements a semi-supervised learning driven graph neural network for few-shot fault diagnosis. 
The framework couples an adaptive graph structure learner with a consistency-regularised semi-supervised objective, and uses a class-conditional denoising diffusion probabilistic model to expand the labelled set during training. 
The project covers the proposed framework, ten reference baselines, four augmentation strategies, hyperparameter analyses, ablation studies, cross-dataset transfer, and noise robustness evaluation.

## Requirements

- Python 3.10
- PyTorch 2.1
- NumPy 1.26
- SciPy 1.11
- PyYAML 6.0
- scikit-learn 1.3
- einops 0.7
- tqdm 4.66

## Installation

Create a virtual environment and install dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Configuration

YAML files under `configs/` hold runtime parameters. Each dataset-specific config exposes a `remote_url` field set to the placeholder string `<insert_github_raw_url_here>`. 
Replace the placeholder with the GitHub raw URL of the archive that hosts the corresponding dataset before running any experiment that depends on that dataset. Cache directories default to `~/.cache/papercode_r1/` and can be overridden on the command line.

## Execution Steps

Run the following commands from the project root with Windows PowerShell:

1. `python -m experiments.prepare_dataset --config configs/cwru.yaml`
2. `python -m experiments.prepare_dataset --config configs/paderborn.yaml`
3. `python -m experiments.prepare_dataset --config configs/simulation.yaml`
4. `python -m experiments.train_diffusion_generator --config configs/cwru.yaml`
5. `python -m experiments.run_cwru_comparison --config configs/cwru.yaml`
6. `python -m experiments.run_paderborn_comparison --config configs/paderborn.yaml`
7. `python -m experiments.run_simulation_evaluation --config configs/simulation.yaml`
8. `python -m experiments.run_label_count_study --config configs/cwru.yaml`
9. `python -m experiments.run_ablation_study --config configs/cwru.yaml`
10. `python -m experiments.run_augmentation_comparison --config configs/cwru.yaml`
11. `python -m experiments.run_hyperparameter_study --config configs/cwru.yaml`
12. `python -m experiments.run_cross_dataset --config configs/default.yaml`
13. `python -m experiments.run_noise_robustness --config configs/cwru.yaml`

## Project Layout

```
PaperCode-R1/
├── README.md
├── requirements.txt
├── configs/
│   ├── default.yaml
│   ├── cwru.yaml
│   ├── paderborn.yaml
│   └── simulation.yaml
├── src/
│   ├── __init__.py
│   ├── data/
│   │   ├── __init__.py
│   │   ├── remote_fetch.py
│   │   ├── cwru_loader.py
│   │   ├── paderborn_loader.py
│   │   ├── simulation_generator.py
│   │   ├── preprocessing.py
│   │   ├── node_construction.py
│   │   ├── graph_augmentation.py
│   │   └── dataset.py
│   ├── models/
│   │   ├── __init__.py
│   │   ├── feature_extractor.py
│   │   ├── similarity_metric.py
│   │   ├── graph_structure_learner.py
│   │   ├── graph_convolution.py
│   │   ├── graph_pooling.py
│   │   ├── classifier_head.py
│   │   ├── diffusion_model.py
│   │   ├── ssl_gnn_framework.py
│   │   └── baselines/
│   │       ├── __init__.py
│   │       ├── cnn.py
│   │       ├── wdcnn.py
│   │       ├── mscnn.py
│   │       ├── dctln.py
│   │       ├── mrf_gcn.py
│   │       ├── maml.py
│   │       ├── fsm3.py
│   │       ├── sgcn.py
│   │       ├── mixmatch.py
│   │       └── fixmatch.py
│   ├── losses/
│   │   ├── __init__.py
│   │   ├── supervised.py
│   │   ├── consistency.py
│   │   ├── sparsity.py
│   │   ├── laplacian_smoothing.py
│   │   └── diffusion_loss.py
│   ├── augmentations/
│   │   ├── __init__.py
│   │   ├── signal_transforms.py
│   │   ├── mixup.py
│   │   ├── smote.py
│   │   └── conditional_gan.py
│   ├── training/
│   │   ├── __init__.py
│   │   ├── trainer.py
│   │   ├── ssl_trainer.py
│   │   ├── diffusion_trainer.py
│   │   ├── meta_trainer.py
│   │   └── schedules.py
│   ├── evaluation/
│   │   ├── __init__.py
│   │   ├── metrics.py
│   │   └── evaluator.py
│   └── utils/
│       ├── __init__.py
│       ├── config.py
│       ├── seed.py
│       ├── logger.py
│       └── checkpoint.py
└── experiments/
    ├── __init__.py
    ├── prepare_dataset.py
    ├── train_diffusion_generator.py
    ├── run_cwru_comparison.py
    ├── run_paderborn_comparison.py
    ├── run_simulation_evaluation.py
    ├── run_label_count_study.py
    ├── run_ablation_study.py
    ├── run_augmentation_comparison.py
    ├── run_hyperparameter_study.py
    ├── run_cross_dataset.py
    └── run_noise_robustness.py
```
