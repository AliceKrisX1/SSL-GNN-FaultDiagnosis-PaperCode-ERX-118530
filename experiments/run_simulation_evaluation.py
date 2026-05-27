# Author: Haoqin Zhang
# Module: simulation evaluation

"""Evaluate the proposed framework on the procedural simulation dataset."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.data.dataset import GraphSampleDataset, make_few_shot_indices
from src.data.preprocessing import sliding_window_split, standardize_signal
from src.models import SemiSupervisedGNNFramework
from src.training import SSLGraphTrainer
from src.training.ssl_trainer import SSLTrainConfig
from src.utils import build_logger, load_config, merge_overrides, set_global_seed
from src.evaluation import MultiSeedEvaluator


def _windowise(raw: np.ndarray, labels: np.ndarray, window_length: int, overlap: float):
    out_data, out_labels = [], []
    for sample, label in zip(raw, labels):
        windows = sliding_window_split(sample, window_length, overlap)
        windows = standardize_signal(windows)
        out_data.append(windows)
        out_labels.extend([label] * windows.shape[0])
    return np.concatenate(out_data, axis=0), np.asarray(out_labels, dtype=np.int64)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args()
    cfg = merge_overrides(load_config(args.config), args.overrides)
    logger = build_logger("simulation_eval")
    work_dir = Path(cfg["work_dir"]).expanduser()
    archive = np.load(work_dir / "simulation_dataset.npz", allow_pickle=True)
    raw_data = archive["data"]
    raw_labels = archive["labels"]
    data, labels = _windowise(raw_data, raw_labels, cfg["signal"]["window_length"], cfg["signal"]["overlap_ratio"])
    num_classes = cfg["model"]["num_classes"]
    device = torch.device(cfg["device"] if torch.cuda.is_available() else "cpu")

    def runner(seed: int) -> float:
        set_global_seed(seed)
        rng = np.random.default_rng(seed)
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

    summary = MultiSeedEvaluator(list(range(cfg["evaluation"]["num_seeds"]))).run(runner)
    logger.info("simulation mean %.6f std %.6f", summary["mean"], summary["std"])
    print(f"simulation mean={summary['mean']:.6f} std={summary['std']:.6f}")


if __name__ == "__main__":
    main()
