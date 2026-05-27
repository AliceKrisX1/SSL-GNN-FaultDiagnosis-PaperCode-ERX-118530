# Author: Haoqin Zhang
# Module: dataset preparation script

"""Materialise window tensors for one dataset based on a config file."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from src.data.cwru_loader import load_cwru_split
from src.data.paderborn_loader import load_paderborn_split
from src.data.remote_fetch import fetch_remote_archive
from src.data.simulation_generator import BearingGeometry, generate_simulation_dataset
from src.utils import build_logger, load_config, merge_overrides, set_global_seed


def _prepare_public(cfg: dict, logger) -> Path:
    dataset_cfg = cfg["dataset"]
    cache_dir = Path(cfg["cache_dir"]).expanduser()
    archive = fetch_remote_archive(
        url=dataset_cfg["remote_url"],
        local_cache_dir=cache_dir,
        archive_filename=dataset_cfg["archive_filename"],
    )
    logger.info("archive ready at %s", archive)
    return archive


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args()

    cfg = merge_overrides(load_config(args.config), args.overrides)
    set_global_seed(cfg["seed"])
    logger = build_logger("prepare_dataset")
    work_dir = Path(cfg["work_dir"]).expanduser()
    work_dir.mkdir(parents=True, exist_ok=True)

    name = cfg["dataset"]["name"]
    if name == "cwru":
        archive_dir = _prepare_public(cfg, logger)
        data, labels, classes = load_cwru_split(
            cache_dir=str(archive_dir),
            files_per_class=cfg["dataset"]["files_per_class"],
            drive_end_key=cfg["dataset"]["drive_end_key"],
            fan_end_key=cfg["dataset"]["fan_end_key"],
            window_length=cfg["signal"]["window_length"],
            overlap_ratio=cfg["signal"]["overlap_ratio"],
        )
    elif name == "paderborn":
        archive_dir = _prepare_public(cfg, logger)
        data, labels, classes = load_paderborn_split(
            cache_dir=str(archive_dir),
            files_per_class=cfg["dataset"]["files_per_class"],
            acceleration_key=cfg["dataset"]["acceleration_key"],
            current_key=cfg["dataset"]["current_key"],
            window_length=cfg["signal"]["window_length"],
            overlap_ratio=cfg["signal"]["overlap_ratio"],
        )
    elif name == "simulation":
        sim = cfg["simulation"]
        bearing = BearingGeometry(**sim["bearing"])
        data, labels, classes = generate_simulation_dataset(
            samples_per_class=cfg["dataset"]["samples_per_class"],
            num_channels=cfg["dataset"]["num_channels"],
            sample_rate=sim["sample_rate"],
            duration=sim["signal_duration_s"],
            shaft_hz=sim["shaft_frequency_hz"],
            bearing=bearing,
            contact_stiffness=sim["contact_stiffness"],
            damping_ratio=sim["damping_ratio"],
            load_force_n=sim["load_force_n"],
            noise_color=sim["noise"]["color"],
            snr_db=sim["noise"]["snr_db"],
            fault_classes=cfg["dataset"]["fault_classes"],
            seed=cfg["seed"],
        )
    else:
        raise ValueError(f"unknown dataset: {name}")

    output = work_dir / f"{name}_dataset.npz"
    np.savez(output, data=data, labels=labels, classes=np.array(classes))
    logger.info("saved %d windows to %s", data.shape[0], output)


if __name__ == "__main__":
    main()
