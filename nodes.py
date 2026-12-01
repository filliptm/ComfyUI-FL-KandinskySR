from comfy_api.latest import io

from .modules import ATTENTION_MODES, OFFICIAL, PRECISIONS, PRUNED, ensure_model_files, load_kandinsky_sr, upscale_images


KandinskySRModelIO = io.Custom("KANDINSKY_SR_MODEL")


class FLKandinskySRModelLoader(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="FLKandinskySRModelLoader",
            display_name="FL Kandinsky SR Model Loader",
            category="FL/KandinskySR",
            description="Load Kandinsky ImageSR 2.0 (transformer + FLUX VAE), official or pruned, from models/kandinsky_sr. Missing files download from Hugging Face only when this node executes.",
            search_aliases=["kandinsky", "super resolution", "image upscale", "sr", "upscaler"],
            inputs=[
                io.Boolean.Input(
                    "download_if_missing",
                    default=True,
                    tooltip="Download the selected variant into models/kandinsky_sr when it is missing: 10.4 GB for the official model, 4.3 GB for Prune-2.7B.",
                ),
                io.Combo.Input(
                    "precision",
                    options=list(PRECISIONS),
                    default="bf16",
                    tooltip="bf16 (9.8 GB of weights, 4 GB for Prune-2.7B) matches the reference. fp32 doubles memory for no visible gain.",
                ),
                io.Combo.Input(
                    "attention",
                    options=list(ATTENTION_MODES),
                    default="auto",
                    tooltip="auto: ComfyUI's attention setting. sdpa: PyTorch scaled_dot_product_attention. sage: SageAttention if installed.",
                ),
                io.Boolean.Input(
                    "torch_compile",
                    default=False,
                    tooltip="Compile the transformer blocks with torch.compile (needs Triton; triton-windows on Windows). About 20% faster per tile after a one-time compile of roughly a minute.",
                ),
                io.Combo.Input(
                    "variant",
                    options=[OFFICIAL, PRUNED],
                    default=OFFICIAL,
                    optional=True,
                    tooltip="Prune-2.7B is lvladikov's community prune of the official model (12 of 20 attention heads, half the feed-forward, distilled back from the original): 4.3 GB download, about half the weight memory, faster per tile.",
                ),
            ],
            outputs=[KandinskySRModelIO.Output("model")],
        )

    @classmethod
    def execute(cls, download_if_missing, precision, attention, torch_compile, variant=OFFICIAL):
        return io.NodeOutput(load_kandinsky_sr(*ensure_model_files(variant, download_if_missing), precision, attention, torch_compile))


class FLKandinskySRUpscale(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="FLKandinskySRUpscale",
            display_name="FL Kandinsky SR Upscale",
            category="FL/KandinskySR",
            description="One-step diffusion super-resolution, x2 or x4. The image is processed in 1024 px output tiles blended with Hanning windows, so any size works. Batches are upscaled image by image.",
            search_aliases=["kandinsky", "super resolution", "image upscale", "sr", "x4", "x2"],
            inputs=[
                KandinskySRModelIO.Input("model"),
                io.Image.Input("images"),
                io.Combo.Input("upscale_factor", options=["4", "2"], default="4"),
                io.Int.Input(
                    "creativity",
                    default=4,
                    min=0,
                    max=11,
                    display_mode=io.NumberDisplay.slider,
                    tooltip="Strength. 0..8 are the calibrated levels and 4 is the model default; lower stays closer to the input, higher invents more detail. 9..11 go past the calibration.",
                ),
                io.Float.Input(
                    "overlap",
                    default=0.25,
                    min=0.0,
                    max=0.75,
                    step=0.05,
                    tooltip="Tile overlap. 0.25 is the reference; more overlap is smoother but slower.",
                ),
                io.Int.Input(
                    "tile_batch_size",
                    default=1,
                    min=1,
                    max=32,
                    tooltip="Tiles encoded, denoised and decoded together. The model is compute-bound, so 1 is as fast as larger batches; each extra tile adds about 2.5 GB of VRAM.",
                ),
                io.Float.Input(
                    "boost",
                    default=1.0,
                    min=0.0,
                    max=2.0,
                    step=0.05,
                    optional=True,
                    tooltip="Scales the correction step. 1.0 is the model's own; below blends back toward the input, above pushes sharper and invents more. Past about 1.3 it turns crunchy and overprocessed.",
                ),
            ],
            outputs=[io.Image.Output("images")],
        )

    @classmethod
    def execute(cls, model, images, upscale_factor, creativity, overlap, tile_batch_size, boost=1.0):
        return io.NodeOutput(upscale_images(model, images, int(upscale_factor), creativity, overlap, tile_batch_size, boost))
