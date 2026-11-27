from pathlib import Path

import folder_paths
from comfy_api.latest import ComfyExtension


folder_paths.add_model_folder_path(
    "kandinsky_sr",
    str(Path(folder_paths.models_dir) / "kandinsky_sr"),
    is_default=True,
)

from .nodes import FLKandinskySRModelLoader, FLKandinskySRUpscale


class FLKandinskySRExtension(ComfyExtension):
    async def get_node_list(self):
        return [
            FLKandinskySRModelLoader,
            FLKandinskySRUpscale,
        ]


async def comfy_entrypoint():
    return FLKandinskySRExtension()


WEB_DIRECTORY = "./web"

__all__ = ["comfy_entrypoint", "FLKandinskySRExtension", "WEB_DIRECTORY"]
