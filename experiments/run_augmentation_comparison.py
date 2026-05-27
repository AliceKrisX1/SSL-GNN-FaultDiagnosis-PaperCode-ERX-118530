# Author: Haoqin Zhang
# Module: augmentation comparison

"""Compare five augmentation strategies plus the diffusion-based augmentation."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.augmentations import (
    ConditionalGAN1D,
    gaussian_noise_injection,
    mixup_signals,
    smote_oversample,
    time_shift_amplitude_scale,
)
from src.data.dataset import GraphSampleDataset, make_few_shot_indices
from src.models import ConditionalDDPM, SemiSupervisedGNNFramework
from src.training import SSLGraphTrainer
from src.training.ssl_trainer import SSLTrainConfig
from src.utils import build_logger, load_config, load_checkpoint, merge_overrides, set_global_seed
from src.evaluation import MultiSeedEvaluator


def _augment(method: str, data: np.ndarray, labels: np.ndarray, cfg: dict, device: torch.device) -> tuple:
    rng = np.random.default_rng(int(torch.empty((), dtype=torch.int64).random_().item()))
    if method == "gaussian":
        extra = np.stack([gaussian_noise_injection(d, 0.05, rng) for d in data], axis=0)
        return np.concatenate([data, extra], axis=0), np.concatenate([labels, labels], axis=0)
    if method == "time_shift":
        extra = np.stack([time_shift_amplitude_scale(d, 64, (0.8, 1.2), rng) for d in data], axis=0)
        return np.concatenate([data, extra], axis=0), np.concatenate([labels, labels], axis=0)
    if method == "mixup":
        x = torch.from_numpy(data)
        y = torch.from_numpy(labels)
        mixed_x, mixed_y = mixup_signals(x, y, num_classes=cfg["model"]["num_classes"], alpha=0.4)
        pseudo_labels = mixed_y.argmax(dim=-1).cpu().numpy().astype(np.int64)
        return np.concatenate([data, mixed_x.cpu().numpy()], axis=0), np.concatenate([labels, pseudo_labels], axis=0)
    if method == "smote":
        return smote_oversample(data, labels, samples_per_class=int(data.shape[0] / max(1, len(np.unique(labels)))) * 2, rng=rng)
    if method == "cgan":
        in_channels = data.shape[1]
        gan = ConditionalGAN1D(num_classes=cfg["model"]["num_classes"], in_channels=in_channels, signal_length=data.shape[-1]).to(device)
        with torch.no_grad():
            generated_chunks = []
            chunk_labels = []
            for class_idx in range(cfg["model"]["num_classes"]):
                labels_tensor = torch.full((data.shape[0] // cfg["model"]["num_classes"],), class_idx, dtype=torch.long, device=device)
                sample = gan.generate(labels_tensor.shape[0], labels_tensor, device).cpu().numpy()
                generated_chunks.append(sample)
                chunk_labels.append(np.full(labels_tensor.shape[0], class_idx, dtype=np.int64))
        return (
            np.concatenate([data] + generated_chunks, axis=0),
            np.concatenate([labels] + chunk_labels, axis=0),
        )
    if method == "diffusion":
        in_channels = data.shape[1]
        ddpm = ConditionalDDPM(
            in_channels=in_channels,
            num_classes=cfg["model"]["num_classes"],
            timesteps=cfg["diffusion"]["timesteps"],
            beta_start=cfg["diffusion"]["beta_start"],
            beta_end=cfg["diffusion"]["beta_end"],
            unet_channels=tuple(cfg["diffusion"]["unet_channels"]),
            time_embed_dim=cfg["diffusion"]["time_embed_dim"],
            class_embed_dim=cfg["diffusion"]["class_embed_dim"],
        ).to(device)
        ckpt = Path(cfg["work_dir"]).expanduser() / f"{cfg['dataset']['name']}_ddpm.pt"
        if ckpt.exists():
            ddpm.load_state_dict(load_checkpoint(str(ckpt), map_location=str(device))["state_dict"])
        ddpm.eval()
        new_data = []
        new_labels = []
        per_class = cfg["diffusion"]["generated_multiplier"] * cfg["few_shot"]["shots_per_class"]
        for class_idx in range(cfg["model"]["num_classes"]):
            labels_tensor = torch.full((per_class,), class_idx, dtype=torch.long, device=device)
            samples = ddpm.sample(per_class, data.shape[-1], in_channels, labels_tensor, device).cpu().numpy()
            new_data.append(samples)
            new_labels.append(np.full(per_class, class_idx, dtype=np.int64))
        return (
            np.concatenate([data] + new_data, axis=0),
            np.concatenate([labels] + new_labels, axis=0),
        )
    return data, labels


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args()
    cfg = merge_overrides(load_config(args.config), args.overrides)
    logger = build_logger("augmentation_comparison")
    work_dir = Path(cfg["work_dir"]).expanduser()
    archive = np.load(work_dir / f"{cfg['dataset']['name']}_dataset.npz", allow_pickle=True)
    data = archive["data"]
    labels = archive["labels"]
    num_classes = cfg["model"]["num_classes"]
    device = torch.device(cfg["device"] if torch.cuda.is_available() else "cpu")
    seeds = list(range(cfg["evaluation"]["num_seeds"]))

    for method in ["gaussian", "time_shift", "mixup", "smote", "cgan", "diffusion"]:
        def runner(seed: int, method=method) -> float:
            set_global_seed(seed)
            rng = np.random.default_rng(seed)
            labelled_idx, unlabelled_idx = make_few_shot_indices(labels, cfg["few_shot"]["shots_per_class"], rng)
            aug_data, aug_labels = _augment(method, data[labelled_idx], labels[labelled_idx], cfg, device)
            common = dict(
                num_sub=cfg["signal"]["sub_segments"],
                sub_overlap=cfg["signal"]["sub_segment_overlap"],
                stft_window=cfg["stft"]["window_length"],
                stft_hop=cfg["stft"]["hop_length"],
            )
            labelled = GraphSampleDataset(aug_data, aug_labels, **common)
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

        summary = MultiSeedEvaluator(seeds).run(runner)
        logger.info("aug %s mean %.6f std %.6f", method, summary["mean"], summary["std"])
        print(f"aug={method} mean={summary['mean']:.6f} std={summary['std']:.6f}")


if __name__ == "__main__":
    main()
