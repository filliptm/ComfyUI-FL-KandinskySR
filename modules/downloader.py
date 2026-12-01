import logging
from pathlib import Path

import folder_paths
from huggingface_hub import snapshot_download


MODEL_FOLDER = "kandinsky_sr"
OFFICIAL = "Kandinsky-ImageSR-2.0"
PRUNED = "Kandinsky-ImageSR-2.0-Prune-2.7B"
VAE_FILE = "vae/diffusion_pytorch_model.safetensors"
# folder -> (repo, pinned revision, transformer config, transformer weights)
VARIANTS = {
    OFFICIAL: (
        "kandinskylab/Kandinsky-ImageSR-2.0",
        "7d5b5ed7def0b45b98f398c0b295a6b1658863db",
        "transformer/config.json",
        tuple(f"transformer/diffusion_pytorch_model-0000{i}-of-00003.safetensors" for i in (1, 2, 3)),
    ),
    PRUNED: (
        "lvladikov/Kandinsky-ImageSR-2.0-Prune-2.7B",
        "861ff98b005359230c6331ad3d73e90e06e1baf4",
        "config.json",
        ("kandinsky_imagesr_2.0_2.7B.safetensors",),
    ),
}


def _ensure_files(name, files, download_if_missing):
    for root in folder_paths.get_folder_paths(MODEL_FOLDER):
        path = Path(root) / name
        if all((path / file).is_file() for file in files):
            return path
    repo, revision = VARIANTS[name][:2]
    target = Path(folder_paths.get_folder_paths(MODEL_FOLDER)[0]) / name
    if not download_if_missing:
        raise FileNotFoundError(
            f"{name} not found in {target}. Enable download_if_missing or download https://huggingface.co/{repo} there."
        )
    logging.info("Downloading %s from %s to %s", ", ".join(files), repo, target)
    snapshot_download(repo, revision=revision, allow_patterns=list(files), local_dir=target)
    return target


def ensure_model_files(variant, download_if_missing):
    """Returns (config path, transformer weight paths, VAE path). Every variant uses the official FLUX VAE."""
    _, _, config, weights = VARIANTS[variant]
    path = _ensure_files(variant, (config, *weights), download_if_missing)
    vae = _ensure_files(OFFICIAL, (VAE_FILE,), download_if_missing) / VAE_FILE
    return path / config, [path / file for file in weights], vae
