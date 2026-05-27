# Author: Haoqin Zhang
# Module: cross-dataset experiment

"""Train on the source archive and fine-tune on the target archive in the few-shot setting."""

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


def _make_model(cfg: dict, sample_shape, in_channels: int, num_classes: int) -> SemiSupervisedGNNFramework:
    return SemiSupervisedGNNFramework(
        in_channels=in_channels,
        node_feature_channels=sample_shape[1],
        node_freq_bins=sample_shape[-2],
        hidden_dim=cfg["model"]["hidden_dim"],
        projection_dim=cfg["model"]["projection_dim"],
        num_gcn_layers=cfg["model"]["num_gcn_layers"],
        gcn_dropout=cfg["model"]["gcn_dropout"],
        graph_temperature=cfg["model"]["graph_temperature"],
        num_classes=num_classes,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--source-config", type=str, default="configs/cwru.yaml")
    parser.add_argument("--target-config", type=str, default="configs/paderborn.yaml")
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args()
    cfg_default = merge_overrides(load_config(args.config), args.overrides)
    cfg_source = merge_overrides(load_config(args.source_config), args.overrides)
    cfg_target = merge_overrides(load_config(args.target_config), args.overrides)
    logger = build_logger("cross_dataset")
    work_dir = Path(cfg_default["work_dir"]).expanduser()
    source = np.load(work_dir / f"{cfg_source['dataset']['name']}_dataset.npz", allow_pickle=True)
    target = np.load(work_dir / f"{cfg_target['dataset']['name']}_dataset.npz", allow_pickle=True)
    device = torch.device(cfg_default["device"] if torch.cuda.is_available() else "cpu")

    common = dict(
        num_sub=cfg_default["signal"]["sub_segments"],
        sub_overlap=cfg_default["signal"]["sub_segment_overlap"],
        stft_window=cfg_default["stft"]["window_length"],
        stft_hop=cfg_default["stft"]["hop_length"],
    )
    source_data = source["data"]
    source_labels = source["labels"]
    target_data = target["data"]
    target_labels = target["labels"]
    min_channels = min(source_data.shape[1], target_data.shape[1])
    source_data = source_data[:, :min_channels, :]
    target_data = target_data[:, :min_channels, :]

    def runner(seed: int) -> float:
        set_global_seed(seed)
        rng = np.random.default_rng(seed)
        src_dataset = GraphSampleDataset(source_data, source_labels, **common)
        sample = src_dataset[0][0]
        num_classes = max(cfg_source["model"]["num_classes"], cfg_target["model"]["num_classes"])
        model = _make_model(cfg_default, sample.shape, in_channels=min_channels, num_classes=num_classes)
        optimizer = torch.optim.Adam(model.parameters(), lr=cfg_default["optimizer"]["learning_rate"], weight_decay=cfg_default["optimizer"]["weight_decay"])
        src_unlabelled_idx, _ = make_few_shot_indices(source_labels, cfg_default["few_shot"]["shots_per_class"], rng)
        ssl_cfg = SSLTrainConfig(
            lambda_u=cfg_default["ssl"]["lambda_u"],
            lambda_sparsity=cfg_default["ssl"]["lambda_sparsity"],
            lambda_laplacian=cfg_default["ssl"]["lambda_laplacian"],
            confidence_threshold=cfg_default["ssl"]["confidence_threshold"],
            warmup_epochs=cfg_default["ssl"]["warmup_epochs"],
            total_epochs=cfg_default["optimizer"]["epochs"],
        )
        trainer = SSLGraphTrainer(model=model, optimizer=optimizer, device=device, config=ssl_cfg, logger=logger)
        trainer.fit(
            DataLoader(GraphSampleDataset(source_data[src_unlabelled_idx], source_labels[src_unlabelled_idx], **common), batch_size=cfg_default["optimizer"]["batch_size"], shuffle=True),
            DataLoader(src_dataset, batch_size=cfg_default["optimizer"]["batch_size"], shuffle=True),
        )
        tgt_labelled_idx, tgt_unlabelled_idx = make_few_shot_indices(target_labels, cfg_default["few_shot"]["shots_per_class"], rng)
        target_eval = GraphSampleDataset(target_data, target_labels, **common)
        trainer.fit(
            DataLoader(GraphSampleDataset(target_data[tgt_labelled_idx], target_labels[tgt_labelled_idx], **common), batch_size=cfg_default["optimizer"]["batch_size"], shuffle=True),
            DataLoader(GraphSampleDataset(target_data[tgt_unlabelled_idx], target_labels[tgt_unlabelled_idx], **common), batch_size=cfg_default["optimizer"]["batch_size"], shuffle=True),
            DataLoader(target_eval, batch_size=cfg_default["optimizer"]["batch_size"], shuffle=False),
        )
        return trainer.evaluate(DataLoader(target_eval, batch_size=cfg_default["optimizer"]["batch_size"], shuffle=False))

    summary = MultiSeedEvaluator(list(range(cfg_default["evaluation"]["num_seeds"]))).run(runner)
    logger.info("cross-dataset mean %.6f std %.6f", summary["mean"], summary["std"])
    print(f"cross_dataset mean={summary['mean']:.6f} std={summary['std']:.6f}")


if __name__ == "__main__":
    main()
