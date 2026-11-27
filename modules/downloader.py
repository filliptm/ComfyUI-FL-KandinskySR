import logging
from pathlib import Path

import folder_paths
from huggingface_hub import snapshot_download


MODEL_FOLDER = "kandinsky_sr"
MODEL_NAME = "Kandinsky-ImageSR-2.0"
REPO_ID = "kandinskylab/Kandinsky-ImageSR-2.0"
REVISION = "7d5b5ed7def0b45b98f398c0b295a6b1658863db"
TRANSFORMER_SHARDS = tuple(f"diffusion_pytorch_model-0000{i}-of-00003.safetensors" for i in (1, 2, 3))
REQUIRED_FILES = (
    "transformer/config.json",
    *(f"transformer/{name}" for name in TRANSFORMER_SHARDS),
    "vae/diffusion_pytorch_model.safetensors",
)


def _complete(path):
    return all((path / name).is_file() for name in REQUIRED_FILES)


def ensure_model_dir(download_if_missing):
    for root in folder_paths.get_folder_paths(MODEL_FOLDER):
        path = Path(root) / MODEL_NAME
        if _complete(path):
            return path
    target = Path(folder_paths.get_folder_paths(MODEL_FOLDER)[0]) / MODEL_NAME
    if not download_if_missing:
        raise FileNotFoundError(
            f"Kandinsky ImageSR 2.0 not found in {target}. "
            f"Enable download_if_missing or download https://huggingface.co/{REPO_ID} there."
        )
    logging.info("Downloading Kandinsky ImageSR 2.0 (10.4 GB) from %s to %s", REPO_ID, target)
    snapshot_download(
        REPO_ID,
        revision=REVISION,
        allow_patterns=["transformer/*", "vae/*"],
        local_dir=target,
    )
    return target
