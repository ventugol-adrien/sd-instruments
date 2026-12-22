# sd-instruments

The default `uv sync` installs only NumPy and Pillow for detail and depth
scoring. For CLIP and GPU timing, select **one** backend:

```bash
uv sync --python 3.12 --extra rocm  # AMD ROCm 7.2
uv sync --python 3.12 --extra cuda  # NVIDIA CUDA 12.8
```

Use the same `--extra` with `uv run` to keep the selected profile active.
The two profiles are mutually exclusive. Both include Transformers.

## CLI reference

From the `sd-instruments` checkout, select a method after the command.
`detail` and `depth` need only the default installation.

| Method | `score METHOD IMAGE` | `compare` and `rank` |
| --- | --- | --- |
| `detail` | [Four detail measurements](#image-detail) | Mean percentage error, lower is closer |
| `depth` | Single-channel depth array | Relative depth similarity, higher is closer |
| `clip` | Normalized image embedding | CLIP cosine similarity, higher is closer |
| `llm` | Normalized description embedding | Semantic cosine similarity, higher is closer |

```bash
uv run score detail "my render.png"
uv run compare detail reference.png euler.png dpmpp_2m.png
uv run rank detail reference.png ../sd-router/*.png
uv run compare depth reference_depth.png candidate_depth.png
uv run --extra rocm rank clip reference.png renders/*.png
uv run --extra llm compare llm reference.png first.png second.png
```

`compare METHOD REFERENCE CANDIDATE...` preserves input order.
`rank METHOD REFERENCE CANDIDATE...` sorts closest first, preserving ties.
Both require at least one candidate. Append `--help` to list available methods.
The CLI builds its subcommands from `SCORERS` and `COMPARATORS` exported
by [image/__init__.py](src/sd_instruments/image/__init__.py).
Each scorer declares a `command`; comparators use their `scorer_type`'s command.

`compare detail` shows signed differences (candidate minus reference).
Its mean absolute percentage error weights the four metrics equally. A zero
reference value contributes 0% for a match and 100% otherwise. A low error
indicates similar detail and contrast, not necessarily similar subject matter.
Keep the reference outside the candidate glob to avoid ranking it against itself.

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
from sd_instruments.image import ClipComparator, ClipScorer

scorer = ClipScorer(device="cpu")
embedding = scorer.score("reference.png")
results = ClipComparator(scorer).compare("reference.png", "a.png", "b.png")
similarities = [1 - result.error for result in results]
```

Higher scores (toward 1) indicate closer CLIP embeddings, not pixel equality.
The first use downloads `openai/clip-vit-large-patch14` unless cached. Pass
`model_name` to use a local CLIP directory. The default device is CUDA/ROCm
when available, otherwise CPU.

## Image detail

For terminal usage, see the [CLI reference](#cli-reference). In Python:

```python
from sd_instruments.image import DetailComparator, DetailScorer

metrics = DetailScorer().score("render.png")  # or a Pillow image
print(metrics.edge_strength, metrics.laplacian_variance,
      metrics.fine_scale_variation, metrics.contrast)

candidates = ["first.png", "second.png"]
for result in DetailComparator().rank("reference.png", *candidates):
    print(result.image, f"{result.error:.2%}")
```

Each comparator creates its own scorer from the subclass's `scorer_type`
unless you provide one explicitly, e.g. `DetailComparator(scorer=DetailScorer())`.

The scorer runs on CPU without downloading weights. It measures mean gradient
magnitude, variance and mean absolute value of the four-neighbor Laplacian,
and pixel standard deviation, respectively. It uses 8-bit grayscale at native
resolution (minimum 3x3), excludes borders for the Laplacian, and uses
population statistics. Compare like-sized images: noise and sharpening can
raise these measurements without improving image quality.

## Depth map similarity

Compare single-channel depth map images with the same dimensions:

```python
from sd_instruments.image import DepthMapComparator

results = DepthMapComparator().compare("reference_depth.png", "candidate_a.png", "candidate_b.png")
scores = [100 * (1 - result.error) for result in results]
```

Scores range from 0 to 100. The scorer subtracts mean absolute pixel error
relative to the reference map's mean absolute depth, with negative results
clamped to 0. A score of 100 means the maps are identical. This is a
reference-relative error score, not a percent of pixels that match.

## LLM description similarity

From `sd-instruments`, run `uv sync --extra llm` to install the pinned
[llm release](https://github.com/ventugol-adrien/llm/releases/tag/v0.4.0).
No sibling checkout is needed. Basic image scoring does not install `llm`.
Configure llama-server presets for image input and `/v1/embeddings`:

```sh
export SD_INSTRUMENTS_LLM_VISION_MODEL=your-vision-model
export SD_INSTRUMENTS_LLM_EMBEDDING_MODEL=your-embedding-model
```

```python
from sd_instruments.image import LLMSemanticComparator, LLMSemanticScorer

scorer = LLMSemanticScorer(seed=42)
results = LLMSemanticComparator(scorer).compare("reference.png", "candidate_a.png", "candidate_b.png")
scores = [1 - result.error for result in results]
```

The scorer asks the vision model to describe each image with the same prompt and
seed and embeds those descriptions with the configured embedding model.
The comparator uses cosine similarity. Scores range from -1 to 1; higher scores indicate
more semantically similar descriptions. The `llm` package is imported only
when constructing this scorer. In an async application, use
`await scorer.score_async(image)` or `await scorer.score_many_async(*images)`
to extract embeddings without starting a nested event loop.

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