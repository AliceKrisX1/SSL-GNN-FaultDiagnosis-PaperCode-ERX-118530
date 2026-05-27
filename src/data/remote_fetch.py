# Author: Haoqin Zhang
# Module: remote archive download

"""Generic download helper that retrieves an archive from a remote location."""

from __future__ import annotations

import hashlib
import os
import shutil
import urllib.request
import zipfile
from pathlib import Path
from typing import Optional


def _expand(path: str | os.PathLike) -> Path:
    return Path(os.path.expanduser(os.path.expandvars(str(path))))


def _hash_url(url: str) -> str:
    return hashlib.sha1(url.encode("utf-8")).hexdigest()[:12]


def fetch_remote_archive(
    url: str,
    local_cache_dir: str | os.PathLike,
    archive_filename: Optional[str] = None,
    extract: bool = True,
    force: bool = False,
) -> Path:
    """Download an archive into the cache directory and optionally extract it."""
    if not url or url.startswith("<insert"):
        raise ValueError("The provided remote URL is a placeholder; set it in the config file.")
    cache = _expand(local_cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    name = archive_filename or f"{_hash_url(url)}.bin"
    target = cache / name
    if force or not target.exists():
        with urllib.request.urlopen(url) as response, target.open("wb") as handle:
            shutil.copyfileobj(response, handle)
    if extract and target.suffix.lower() == ".zip":
        extract_dir = cache / target.stem
        if force or not extract_dir.exists():
            extract_dir.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(target) as archive:
                archive.extractall(extract_dir)
        return extract_dir
    return target
