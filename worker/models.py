"""The two GPU models, loaded lazily and one at a time (a T4 cannot hold both).

Loaders are injectable, so tests use fakes and need neither torch nor a GPU.
"""

import gc
import io
from collections.abc import Callable

IMAGE_MODEL = "stabilityai/sdxl-turbo"
CLIP_MODEL = "Lightricks/LTX-Video"


def load_torch():
    import torch

    return torch


def load_image_pipeline():
    import torch
    from diffusers import AutoPipelineForText2Image

    pipe = AutoPipelineForText2Image.from_pretrained(IMAGE_MODEL, dtype=torch.float16, variant="fp16")
    return pipe.to("cuda")


def load_clip_pipeline():
    import torch
    from diffusers import LTXImageToVideoPipeline

    pipe = LTXImageToVideoPipeline.from_pretrained(CLIP_MODEL, dtype=torch.bfloat16)
    pipe.enable_model_cpu_offload()
    return pipe


def free_gpu() -> None:
    gc.collect()
    try:
        torch = load_torch()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


class Models:
    """Holds at most one pipeline. Asking for the other one frees the first."""

    def __init__(
        self,
        load_image: Callable = load_image_pipeline,
        load_clip: Callable = load_clip_pipeline,
        free: Callable[[], None] = free_gpu,
    ):
        self.loaders = {"image": load_image, "clip": load_clip}
        self.free = free
        self.kind: str | None = None
        self.pipe = None
        self.loads: list[str] = []

    def get(self, kind: str):
        if self.kind != kind:
            self.unload()
            self.pipe = self.loaders[kind]()
            self.kind = kind
            self.loads.append(kind)
        return self.pipe

    def unload(self) -> None:
        self.pipe, self.kind = None, None
        self.free()  # after the reference is gone, so the memory can really be released

    # Generation. Each returns the bytes to upload and its content type.

    def make_image(self, prompt: str, params: dict) -> tuple[bytes, str]:
        pipe = self.get("image")
        result = pipe(
            prompt=prompt,
            width=params["width"],
            height=params["height"],
            num_inference_steps=params["steps"],
            guidance_scale=0.0,  # SDXL-Turbo is trained without guidance
        )
        buffer = io.BytesIO()
        result.images[0].save(buffer, "PNG")
        return buffer.getvalue(), "image/png"

    def make_clip(self, prompt: str, image, params: dict, out_path: str) -> tuple[bytes, str]:
        pipe = self.get("clip")
        frames = pipe(
            image=image.convert("RGB").resize((params["width"], params["height"])),
            prompt=prompt,
            negative_prompt=params.get("negative_prompt", ""),
            width=params["width"],
            height=params["height"],
            num_frames=params["num_frames"],
            num_inference_steps=params["steps"],
        ).frames[0]
        from diffusers.utils import export_to_video

        export_to_video(frames, out_path, fps=params.get("fps", 24))
        with open(out_path, "rb") as handle:
            return handle.read(), "video/mp4"
