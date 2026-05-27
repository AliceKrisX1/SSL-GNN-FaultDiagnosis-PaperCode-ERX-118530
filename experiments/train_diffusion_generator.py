# Author: Haoqin Zhang
# Module: diffusion pre-training script

"""Pre-train the class-conditional DDPM on the labelled few-shot subset."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.data.dataset import BearingWindowDataset, make_few_shot_indices
from src.models import ConditionalDDPM
from src.training import DiffusionTrainer
from src.training.diffusion_trainer import DiffusionTrainConfig
from src.utils import build_logger, load_config, merge_overrides, save_checkpoint, set_global_seed


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args()

    cfg = merge_overrides(load_config(args.config), args.overrides)
    set_global_seed(cfg["seed"])
    logger = build_logger("train_diffusion")

    work_dir = Path(cfg["work_dir"]).expanduser()
    dataset_name = cfg["dataset"]["name"]
    archive = np.load(work_dir / f"{dataset_name}_dataset.npz", allow_pickle=True)
    data = archive["data"]
    labels = archive["labels"]
    rng = np.random.default_rng(cfg["seed"])
    labelled_idx, _ = make_few_shot_indices(labels, cfg["few_shot"]["shots_per_class"], rng)

    dataset = BearingWindowDataset(data[labelled_idx], labels[labelled_idx])
    loader = DataLoader(dataset, batch_size=cfg["optimizer"]["batch_size"], shuffle=True)

    in_channels = data.shape[1] if data.ndim == 3 else 1
    ddpm = ConditionalDDPM(
        in_channels=in_channels,
        num_classes=cfg["model"]["num_classes"],
        timesteps=cfg["diffusion"]["timesteps"],
        beta_start=cfg["diffusion"]["beta_start"],
        beta_end=cfg["diffusion"]["beta_end"],
        unet_channels=tuple(cfg["diffusion"]["unet_channels"]),
        time_embed_dim=cfg["diffusion"]["time_embed_dim"],
        class_embed_dim=cfg["diffusion"]["class_embed_dim"],
    )

    device = torch.device(cfg["device"] if torch.cuda.is_available() else "cpu")
    trainer = DiffusionTrainer(
        ddpm=ddpm,
        device=device,
        config=DiffusionTrainConfig(
            total_epochs=cfg["optimizer"]["epochs"],
            learning_rate=cfg["optimizer"]["learning_rate"],
            weight_decay=cfg["optimizer"]["weight_decay"],
        ),
        logger=logger,
    )
    trainer.fit(loader)

    ckpt_path = work_dir / f"{dataset_name}_ddpm.pt"
    save_checkpoint({"state_dict": ddpm.state_dict(), "config": cfg["diffusion"]}, str(ckpt_path))
    logger.info("saved diffusion checkpoint at %s", ckpt_path)


if __name__ == "__main__":
    main()
