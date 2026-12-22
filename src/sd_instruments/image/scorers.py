"""Single-image measurements and embeddings."""

from __future__ import annotations

import asyncio
import os
from abc import ABC, abstractmethod
from dataclasses import astuple, dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import TYPE_CHECKING, ClassVar

import numpy as np
from PIL import Image

if TYPE_CHECKING:
    import torch

DEFAULT_CLIP_MODEL = "openai/clip-vit-large-patch14"
type ImageSource = Image.Image | str | Path


class BaseScorer[T](ABC):
    """Extract one representation from each image, without comparing images."""

    command: ClassVar[str]

    @abstractmethod
    def score(self, image: ImageSource) -> T:
        raise NotImplementedError

    def score_many(self, *images: ImageSource) -> list[T]:
        return [self.score(image) for image in images]

    def display_score(self, value: T) -> None:
        print(value)


@dataclass(frozen=True)
class DetailMetrics:
    edge_strength: float
    laplacian_variance: float
    fine_scale_variation: float
    contrast: float


class DetailScorer(BaseScorer[DetailMetrics]):
    """Measure native-resolution detail on 8-bit grayscale pixels."""

    command = "detail"
    labels = ("Edge strength", "Laplacian variance", "Fine-scale variation", "Contrast")

    def score(self, image: ImageSource) -> DetailMetrics:
        if isinstance(image, Image.Image):
            gray = image.convert("L")
        else:
            with Image.open(image) as source:
                gray = source.convert("L")
        if min(gray.size) < 3:
            raise ValueError("Detail metrics require at least a 3x3 image")

        pixels = np.asarray(gray, dtype=np.float64)
        dy, dx = np.gradient(pixels)
        laplacian = (
            pixels[:-2, 1:-1]
            + pixels[2:, 1:-1]
            + pixels[1:-1, :-2]
            + pixels[1:-1, 2:]
            - 4 * pixels[1:-1, 1:-1]
        )
        return DetailMetrics(
            edge_strength=np.hypot(dx, dy).mean().item(),
            laplacian_variance=laplacian.var().item(),
            fine_scale_variation=np.abs(laplacian).mean().item(),
            contrast=pixels.std().item(),
        )

    def display_score(self, value: DetailMetrics) -> None:
        print(f"{'Metric':<22}  {'Value':>10}")
        print("-" * 34)
        for label, number in zip(self.labels, astuple(value), strict=True):
            print(f"{label:<22}  {number:>10,.2f}")


class ClipScorer(BaseScorer["torch.Tensor"]):
    """Extract a normalized CLIP image embedding."""

    command = "clip"

    def __init__(
        self, model_name: str | Path = DEFAULT_CLIP_MODEL, device: str = "auto"
    ) -> None:
        try:
            import torch
            from transformers import CLIPModel, CLIPProcessor
        except ModuleNotFoundError as error:
            if error.name not in {"torch", "transformers"}:
                raise
            raise ImportError(
                "ClipScorer requires the 'rocm' or 'cuda' extra of sd-instruments"
            ) from error

        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.model = CLIPModel.from_pretrained(model_name).to(self.device).eval()
        self.processor = CLIPProcessor.from_pretrained(model_name)

    def embed(self, image: ImageSource) -> torch.Tensor:
        import torch
        from torch.nn import functional as F

        if isinstance(image, Image.Image):
            rgb = image.convert("RGB")
        else:
            with Image.open(image) as source:
                rgb = source.convert("RGB")
        batch = self.processor(images=[rgb], return_tensors="pt").to(self.device)
        with torch.inference_mode():
            features = self.model.get_image_features(**batch)
            # Transformers 5 wraps the projected features in a model output.
            if not isinstance(features, torch.Tensor):
                features = features.pooler_output
            return F.normalize(features, dim=-1)[0]

    def score(self, image: ImageSource) -> torch.Tensor:
        return self.embed(image)


def _load_depth_map(source: ImageSource) -> np.ndarray:
    def as_array(image: Image.Image) -> np.ndarray:
        if image.mode not in {"1", "L", "I", "F"} and not image.mode.startswith("I;16"):
            raise ValueError(
                f"Depth maps must be single-channel images, got mode {image.mode!r}"
            )
        return np.asarray(image, dtype=np.float32)

    if isinstance(source, Image.Image):
        return as_array(source)
    with Image.open(source) as image:
        return as_array(image)


class DepthMapScorer(BaseScorer[np.ndarray]):
    """Read a single-channel depth map as floating-point samples."""

    command = "depth"

    def score(self, image: ImageSource) -> np.ndarray:
        return _load_depth_map(image)


class LLMSemanticScorer(BaseScorer[np.ndarray]):
    """Embed a seeded image description using the llm package."""

    command = "llm"

    def __init__(self, seed: int = 0) -> None:
        try:
            from llm import LLMEngine
        except ModuleNotFoundError as error:
            if error.name != "llm":
                raise
            raise ImportError(
                "LLMSemanticScorer requires the optional dependency; "
                "install sd-instruments with its 'llm' extra"
            ) from error

        vision_model_id = os.environ.get("SD_INSTRUMENTS_LLM_VISION_MODEL")
        embedding_model_id = os.environ.get("SD_INSTRUMENTS_LLM_EMBEDDING_MODEL")
        if not vision_model_id or not embedding_model_id:
            raise ValueError(
                "Set SD_INSTRUMENTS_LLM_VISION_MODEL and "
                "SD_INSTRUMENTS_LLM_EMBEDDING_MODEL to use LLMSemanticScorer"
            )

        self.seed = seed
        self.vision_model = vision_model_id
        self.embedding_model = embedding_model_id
        self._engine_type = LLMEngine

    def score(self, image: ImageSource) -> np.ndarray:
        return self.score_many(image)[0]

    def score_many(self, *images: ImageSource) -> list[np.ndarray]:
        return asyncio.run(self.score_many_async(*images))

    async def score_async(self, image: ImageSource) -> np.ndarray:
        return (await self.score_many_async(image))[0]

    async def score_many_async(self, *images: ImageSource) -> list[np.ndarray]:
        if not images:
            return []
        async with self._engine_type() as engine:

            async def describe(path: str | Path) -> str:
                return await engine.generate(
                    "Describe the visible contents of this image.",
                    files=[path],
                    model=self.vision_model,
                    seed=self.seed,
                    schema="",
                )

            descriptions = []
            for source in images:
                if isinstance(source, Image.Image):
                    with NamedTemporaryFile(suffix=".png") as file:
                        source.convert("RGB").save(file, format="PNG")
                        file.flush()
                        descriptions.append(await describe(file.name))
                else:
                    descriptions.append(await describe(source))

            vectors = [
                await engine.embed(text, model=self.embedding_model)
                for text in descriptions
            ]
            embeddings = np.asarray(vectors, dtype=np.float32)
            norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
            embeddings = embeddings / np.maximum(norms, 1e-12)
            return list(embeddings)
