# Author: Haoqin Zhang
# Module: noise robustness sweep

"""SNR sweep on the chosen dataset for the proposed framework and baselines."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.data.dataset import BearingWindowDataset, GraphSampleDataset, make_few_shot_indices
from src.data.preprocessing import add_white_gaussian_noise
from src.models import SemiSupervisedGNNFramework
from src.models.baselines import VanillaCNN, WDCNN, MultiScaleCNN, FixMatchClassifier
from src.training import SSLGraphTrainer, Trainer
from src.training.ssl_trainer import SSLTrainConfig
from src.utils import build_logger, load_config, merge_overrides, set_global_seed
from src.evaluation import MultiSeedEvaluator


def _noise_inject(data: np.ndarray, snr_db: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.stack([add_white_gaussian_noise(d, snr_db, rng) for d in data], axis=0)


def _run_baseline(name: str, in_channels: int, num_classes: int) -> torch.nn.Module:
    if name == "cnn":
        return VanillaCNN(in_channels, num_classes)
    if name == "wdcnn":
        return WDCNN(in_channels, num_classes)
    if name == "mscnn":
        return MultiScaleCNN(in_channels, num_classes)
    if name == "fixmatch":
        return FixMatchClassifier(in_channels, num_classes)
    raise ValueError(name)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args()
    cfg = merge_overrides(load_config(args.config), args.overrides)
    logger = build_logger("noise_robustness")
    work_dir = Path(cfg["work_dir"]).expanduser()
    archive = np.load(work_dir / f"{cfg['dataset']['name']}_dataset.npz", allow_pickle=True)
    data = archive["data"]
    labels = archive["labels"]
    num_classes = cfg["model"]["num_classes"]
    device = torch.device(cfg["device"] if torch.cuda.is_available() else "cpu")
    snr_list = cfg.get("noise_robustness", {}).get("snr_db_list", [-4, 0, 4, 8, 12, 16, 20])
    seeds = list(range(cfg["evaluation"]["num_seeds"]))

    for snr in snr_list:
        noisy = _noise_inject(data, float(snr), seed=int(cfg["seed"]))

        def runner_proposed(seed: int) -> float:
            set_global_seed(seed)
            rng = np.random.default_rng(seed)
            labelled_idx, unlabelled_idx = make_few_shot_indices(labels, cfg["few_shot"]["shots_per_class"], rng)
            common = dict(
                num_sub=cfg["signal"]["sub_segments"],
                sub_overlap=cfg["signal"]["sub_segment_overlap"],
                stft_window=cfg["stft"]["window_length"],
                stft_hop=cfg["stft"]["hop_length"],
            )
            labelled = GraphSampleDataset(noisy[labelled_idx], labels[labelled_idx], **common)
            unlabelled = GraphSampleDataset(noisy[unlabelled_idx], labels[unlabelled_idx], **common)
            eval_set = GraphSampleDataset(noisy, labels, **common)
            sample = labelled[0][0]
            model = SemiSupervisedGNNFramework(
                in_channels=noisy.shape[1],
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

        summary = MultiSeedEvaluator(seeds).run(runner_proposed)
        logger.info("snr %s proposed mean %.6f std %.6f", snr, summary["mean"], summary["std"])
        print(f"snr={snr} proposed mean={summary['mean']:.6f} std={summary['std']:.6f}")

        for baseline in ["cnn", "wdcnn", "mscnn", "fixmatch"]:
            def baseline_runner(seed: int, baseline=baseline) -> float:
                set_global_seed(seed)
                rng = np.random.default_rng(seed)
                labelled_idx, _ = make_few_shot_indices(labels, cfg["few_shot"]["shots_per_class"], rng)
                train_set = BearingWindowDataset(noisy[labelled_idx], labels[labelled_idx])
                eval_set = BearingWindowDataset(noisy, labels)
                model = _run_baseline(baseline, noisy.shape[1], num_classes)
                optimizer = torch.optim.Adam(model.parameters(), lr=cfg["optimizer"]["learning_rate"], weight_decay=cfg["optimizer"]["weight_decay"])
                trainer = Trainer(model=model, optimizer=optimizer, device=device, total_epochs=cfg["optimizer"]["epochs"], logger=logger)
                trainer.fit(DataLoader(train_set, batch_size=cfg["optimizer"]["batch_size"], shuffle=True))
                return trainer.evaluate(DataLoader(eval_set, batch_size=cfg["optimizer"]["batch_size"], shuffle=False))

            summary = MultiSeedEvaluator(seeds).run(baseline_runner)
            logger.info("snr %s %s mean %.6f std %.6f", snr, baseline, summary["mean"], summary["std"])
            print(f"snr={snr} {baseline} mean={summary['mean']:.6f} std={summary['std']:.6f}")


if __name__ == "__main__":
    main()
