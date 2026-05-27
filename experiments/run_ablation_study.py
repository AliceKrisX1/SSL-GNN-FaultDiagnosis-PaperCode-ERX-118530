# Author: Haoqin Zhang
# Module: ablation study

"""Six framework variants compared on a single dataset."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.data.dataset import GraphSampleDataset, make_few_shot_indices
from src.models import SemiSupervisedGNNFramework
from src.training import SSLGraphTrainer
from src.training.ssl_trainer import SSLTrainConfig
from src.utils import build_logger, load_config, merge_overrides, set_global_seed
from src.evaluation import MultiSeedEvaluator


VARIANTS = [
    "full",
    "no_adaptive_graph",
    "no_diffusion",
    "no_pseudo_label",
    "no_consistency",
    "supervised_only",
]


def _train_variant(variant: str, cfg: dict, data: np.ndarray, labels: np.ndarray, num_classes: int, device: torch.device, logger) -> float:
    rng = np.random.default_rng(int(torch.empty((), dtype=torch.int64).random_().item()))
    labelled_idx, unlabelled_idx = make_few_shot_indices(labels, cfg["few_shot"]["shots_per_class"], rng)
    common = dict(
        num_sub=cfg["signal"]["sub_segments"],
        sub_overlap=cfg["signal"]["sub_segment_overlap"],
        stft_window=cfg["stft"]["window_length"],
        stft_hop=cfg["stft"]["hop_length"],
    )
    labelled = GraphSampleDataset(data[labelled_idx], labels[labelled_idx], **common)
    unlabelled = GraphSampleDataset(data[unlabelled_idx], labels[unlabelled_idx], **common)
    eval_set = GraphSampleDataset(data, labels, **common)
    sample = labelled[0][0]
    use_adaptive_graph = variant != "no_adaptive_graph"
    model = SemiSupervisedGNNFramework(
        in_channels=data.shape[1],
        node_feature_channels=sample.shape[1],
        node_freq_bins=sample.shape[-2],
        hidden_dim=cfg["model"]["hidden_dim"],
        projection_dim=cfg["model"]["projection_dim"],
        num_gcn_layers=cfg["model"]["num_gcn_layers"],
        gcn_dropout=cfg["model"]["gcn_dropout"],
        graph_temperature=cfg["model"]["graph_temperature"],
        num_classes=num_classes,
        use_adaptive_graph=use_adaptive_graph,
    )
    lambda_u = 0.0 if variant in ("no_consistency", "supervised_only", "no_pseudo_label") else cfg["ssl"]["lambda_u"]
    confidence = 1.01 if variant == "no_pseudo_label" else cfg["ssl"]["confidence_threshold"]
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["optimizer"]["learning_rate"], weight_decay=cfg["optimizer"]["weight_decay"])
    trainer = SSLGraphTrainer(
        model=model,
        optimizer=optimizer,
        device=device,
        config=SSLTrainConfig(
            lambda_u=lambda_u,
            lambda_sparsity=cfg["ssl"]["lambda_sparsity"],
            lambda_laplacian=cfg["ssl"]["lambda_laplacian"],
            confidence_threshold=confidence,
            warmup_epochs=cfg["ssl"]["warmup_epochs"],
            total_epochs=cfg["optimizer"]["epochs"],
        ),
        logger=logger,
    )
    return trainer.fit(
        DataLoader(labelled, batch_size=cfg["optimizer"]["batch_size"], shuffle=True),
        DataLoader(unlabelled, batch_size=cfg["optimizer"]["batch_size"], shuffle=True),
        DataLoader(eval_set, batch_size=cfg["optimizer"]["batch_size"], shuffle=False),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args()
    cfg = merge_overrides(load_config(args.config), args.overrides)
    logger = build_logger("ablation_study")
    work_dir = Path(cfg["work_dir"]).expanduser()
    archive = np.load(work_dir / f"{cfg['dataset']['name']}_dataset.npz", allow_pickle=True)
    data = archive["data"]
    labels = archive["labels"]
    num_classes = cfg["model"]["num_classes"]
    device = torch.device(cfg["device"] if torch.cuda.is_available() else "cpu")
    seeds = list(range(cfg["evaluation"]["num_seeds"]))

    for variant in VARIANTS:
        def runner(seed: int, variant=variant) -> float:
            set_global_seed(seed)
            return _train_variant(variant, cfg, data, labels, num_classes, device, logger)

        summary = MultiSeedEvaluator(seeds).run(runner)
        logger.info("variant %s mean %.6f std %.6f", variant, summary["mean"], summary["std"])
        print(f"variant={variant} mean={summary['mean']:.6f} std={summary['std']:.6f}")


if __name__ == "__main__":
    main()
