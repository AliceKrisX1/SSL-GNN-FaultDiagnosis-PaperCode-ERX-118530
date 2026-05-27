# Author: Haoqin Zhang
# Module: cwru comparison experiment

"""Compare the proposed framework against ten reference baselines on cwru."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.data.dataset import BearingWindowDataset, GraphSampleDataset, make_few_shot_indices
from src.models import SemiSupervisedGNNFramework
from src.models.baselines import (
    DCTLN,
    FSM3Network,
    FixMatchClassifier,
    MAMLNetwork,
    MRFGCN,
    MixMatchClassifier,
    MultiScaleCNN,
    SGCN,
    VanillaCNN,
    WDCNN,
)
from src.training import SSLGraphTrainer, Trainer
from src.training.ssl_trainer import SSLTrainConfig
from src.utils import build_logger, load_config, merge_overrides, set_global_seed
from src.evaluation import MultiSeedEvaluator


def _build_baseline(name: str, in_channels: int, num_classes: int, num_nodes: int) -> torch.nn.Module:
    if name == "cnn":
        return VanillaCNN(in_channels, num_classes)
    if name == "wdcnn":
        return WDCNN(in_channels, num_classes)
    if name == "mscnn":
        return MultiScaleCNN(in_channels, num_classes)
    if name == "dctln":
        return DCTLN(in_channels, num_classes)
    if name == "mrf_gcn":
        return MRFGCN(in_channels=in_channels, num_nodes=num_nodes, node_dim=8, num_classes=num_classes)
    if name == "maml":
        return MAMLNetwork(in_channels, num_classes)
    if name == "fsm3":
        return FSM3Network(in_channels)
    if name == "sgcn":
        return SGCN(in_channels, num_nodes, num_classes)
    if name == "mixmatch":
        return MixMatchClassifier(in_channels, num_classes)
    if name == "fixmatch":
        return FixMatchClassifier(in_channels, num_classes)
    raise ValueError(f"unknown baseline: {name}")


def _train_proposed(cfg: dict, data: np.ndarray, labels: np.ndarray, num_classes: int, device: torch.device, logger) -> float:
    rng = np.random.default_rng(int(torch.empty((), dtype=torch.int64).random_().item()))
    labelled_idx, unlabelled_idx = make_few_shot_indices(labels, cfg["few_shot"]["shots_per_class"], rng)
    in_channels = data.shape[1]
    common = dict(
        num_sub=cfg["signal"]["sub_segments"],
        sub_overlap=cfg["signal"]["sub_segment_overlap"],
        stft_window=cfg["stft"]["window_length"],
        stft_hop=cfg["stft"]["hop_length"],
    )
    labelled = GraphSampleDataset(data[labelled_idx], labels[labelled_idx], **common)
    unlabelled = GraphSampleDataset(data[unlabelled_idx], labels[unlabelled_idx], **common)
    eval_set = GraphSampleDataset(data, labels, **common)

    sample_node = labelled[0][0]
    freq_bins = sample_node.shape[-2]
    model = SemiSupervisedGNNFramework(
        in_channels=in_channels,
        node_feature_channels=sample_node.shape[1],
        node_freq_bins=freq_bins,
        hidden_dim=cfg["model"]["hidden_dim"],
        projection_dim=cfg["model"]["projection_dim"],
        num_gcn_layers=cfg["model"]["num_gcn_layers"],
        gcn_dropout=cfg["model"]["gcn_dropout"],
        graph_temperature=cfg["model"]["graph_temperature"],
        num_classes=num_classes,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["optimizer"]["learning_rate"], weight_decay=cfg["optimizer"]["weight_decay"])
    trainer = SSLGraphTrainer(
        model=model,
        optimizer=optimizer,
        device=device,
        config=SSLTrainConfig(
            lambda_u=cfg["ssl"]["lambda_u"],
            lambda_sparsity=cfg["ssl"]["lambda_sparsity"],
            lambda_laplacian=cfg["ssl"]["lambda_laplacian"],
            confidence_threshold=cfg["ssl"]["confidence_threshold"],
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


def _train_baseline(name: str, cfg: dict, data: np.ndarray, labels: np.ndarray, num_classes: int, num_nodes: int, device: torch.device, logger) -> float:
    rng = np.random.default_rng(int(torch.empty((), dtype=torch.int64).random_().item()))
    labelled_idx, _ = make_few_shot_indices(labels, cfg["few_shot"]["shots_per_class"], rng)
    in_channels = data.shape[1]
    train_set = BearingWindowDataset(data[labelled_idx], labels[labelled_idx])
    eval_set = BearingWindowDataset(data, labels)
    model = _build_baseline(name, in_channels, num_classes, num_nodes)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["optimizer"]["learning_rate"], weight_decay=cfg["optimizer"]["weight_decay"])
    trainer = Trainer(model=model, optimizer=optimizer, device=device, total_epochs=cfg["optimizer"]["epochs"], logger=logger)
    trainer.fit(DataLoader(train_set, batch_size=cfg["optimizer"]["batch_size"], shuffle=True))
    return trainer.evaluate(DataLoader(eval_set, batch_size=cfg["optimizer"]["batch_size"], shuffle=False))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args()
    cfg = merge_overrides(load_config(args.config), args.overrides)
    logger = build_logger("cwru_comparison")
    work_dir = Path(cfg["work_dir"]).expanduser()
    archive = np.load(work_dir / f"{cfg['dataset']['name']}_dataset.npz", allow_pickle=True)
    data = archive["data"]
    labels = archive["labels"]
    num_classes = cfg["model"]["num_classes"]
    num_nodes = cfg["signal"]["sub_segments"]
    device = torch.device(cfg["device"] if torch.cuda.is_available() else "cpu")
    seeds = list(range(cfg["evaluation"]["num_seeds"]))
    evaluator = MultiSeedEvaluator(seeds)

    methods = ["proposed", "cnn", "wdcnn", "mscnn", "dctln", "mrf_gcn", "sgcn", "mixmatch", "fixmatch", "fsm3", "maml"]
    for method in methods:
        def runner(seed: int, method=method) -> float:
            set_global_seed(seed)
            if method == "proposed":
                return _train_proposed(cfg, data, labels, num_classes, device, logger)
            return _train_baseline(method, cfg, data, labels, num_classes, num_nodes, device, logger)

        summary = evaluator.run(runner)
        logger.info("method %s mean %.6f std %.6f", method, summary["mean"], summary["std"])
        print(f"{method} mean={summary['mean']:.6f} std={summary['std']:.6f}")


if __name__ == "__main__":
    main()
