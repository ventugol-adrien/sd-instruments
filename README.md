# sd-instruments

The default `uv sync` installs only NumPy and Pillow for detail and depth
scoring. For CLIP and GPU timing, select **one** backend:

```bash
uv sync --python 3.12 --extra rocm  # AMD ROCm 7.2
uv sync --python 3.12 --extra cuda  # NVIDIA CUDA 12.8
```

Use the same `--extra` with `uv run` to keep the selected profile active.
The two profiles are mutually exclusive. Both include Transformers.

## GPU timing

```python
from sd_instruments import GPUProfile, gpu_range

@GPUProfile("render")
def render(pipe, prompt):
    with gpu_range("pipeline"):
        return pipe(prompt)
```

`GPUProfile` also works as `with GPUProfile("render"):`. Use one CUDA or
ROCm stream. Ranges outside a profile allocate no events. The final event
synchronizes once; `report` (default `print`) receives one summary with call
counts, inclusive `total_ms` and `self_ms` excluding nested ranges. These
are stream intervals including possible idle gaps, not kernel-only times.

## CLIP similarity

Score candidate paths or Pillow images against one reference with CLIP cosine similarity:

```python
from sd_instruments.image import ClipScorer

scorer = ClipScorer(device="cpu")
reference = scorer.embed("reference.png")
scores = scorer.score(reference, ["a.png", "b.png"])
# A one-off comparison still uses a candidate list:
similarity = scorer.score(reference, ["generated.png"])[0]
```

Higher scores (toward 1) indicate closer CLIP embeddings, not pixel equality.
The first use downloads `openai/clip-vit-large-patch14` unless cached. Pass
`model_name` to use a local CLIP directory. The default device is CUDA/ROCm
when available, otherwise CPU.

## Image detail

From the `sd-instruments` checkout, print a table for one image:

```bash
uv run sd-instruments score /path/to/render.png
```

With the package installed, use `sd-instruments score render.png` or
`python -m sd_instruments score render.png`.

```python
from sd_instruments.image import DetailScorer

metrics = DetailScorer().score("render.png")  # or a Pillow image
print(metrics.edge_strength, metrics.laplacian_variance,
      metrics.fine_scale_variation, metrics.contrast)
```

The scorer runs on CPU without downloading weights. It measures mean gradient
magnitude, variance and mean absolute value of the four-neighbor Laplacian,
and pixel standard deviation, respectively. It uses 8-bit grayscale at native
resolution (minimum 3x3), excludes borders for the Laplacian, and uses
population statistics. Compare like-sized images: noise and sharpening can
raise these measurements without improving image quality.

## Depth map similarity

Compare single-channel depth map images with the same dimensions:

```python
from sd_instruments.image import DepthMapScorer

scorer = DepthMapScorer()
scores = scorer.score("reference_depth.png", ["candidate_a.png", "candidate_b.png"])
```

Scores range from 0 to 100. The scorer subtracts mean absolute pixel error
relative to the reference map's mean absolute depth, with negative results
clamped to 0. A score of 100 means the maps are identical. This is a
reference-relative error score, not a percent of pixels that match.

## LLM description similarity

From `sd-instruments`, run `uv sync --extra llm` to install the pinned
[llm release](https://github.com/ventugol-adrien/llm/releases/tag/v0.3.0).
No sibling checkout is needed. Basic image scoring does not install `llm`.
Configure llama-server presets for image input and `/v1/embeddings`:

```sh
export SD_INSTRUMENTS_LLM_VISION_MODEL=your-vision-model
export SD_INSTRUMENTS_LLM_EMBEDDING_MODEL=your-embedding-model
```

```python
from sd_instruments.image import LLMSemanticScorer

scorer = LLMSemanticScorer(seed=42)
scores = scorer.score("reference.png", ["candidate_a.png", "candidate_b.png"])
```

The scorer asks the vision model to describe each image with the same prompt and
seed, embeds those descriptions with the configured embedding model, then
returns cosine similarities. Scores range from -1 to 1; higher scores indicate
more semantically similar descriptions. The `llm` package is imported only
when constructing this scorer. In an async application, use
`await scorer.score_async(reference, images)` instead of `score`.

## Timing

Use `TimingContext` for a block. Its `elapsed` value is seconds and is available
after exit; timings are logged at INFO level even when the block raises.

```python
from sd_instruments import TimingContext, timed

with TimingContext("encode") as timer:
    embedding = scorer.embed("input.png")
print(timer.elapsed)

@timed
def generate():
    ...

@timed(label="model load")
def load_model():
    ...
```

The decorator returns the wrapped function's result and does not suppress errors.