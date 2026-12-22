import sys
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import AsyncMock, MagicMock, Mock, call, patch

import numpy as np
from PIL import Image

from sd_instruments import main
from sd_instruments.image import ClipScorer, DepthMapScorer, DetailScorer, LLMSemanticScorer


class DetailScorerTests(unittest.TestCase):
    def test_score_cli_prints_aligned_metrics(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "test image.png"
            image = Image.new("L", (4, 3))
            image.putpixel((1, 1), 100)
            image.save(path)
            with patch.object(sys, "argv", ["sd-instruments", "score", str(path)]), redirect_stdout(StringIO()) as output:
                main()
        name, header, _, *rows = output.getvalue().splitlines()
        self.assertEqual(name, path.name)
        self.assertEqual(len(rows), 4)
        self.assertTrue(all(len(row) == len(header) for row in rows))
        self.assertRegex(rows[1], r"^Laplacian variance\s+62,500\.00$")

    def test_linear_ramp(self):
        image = Image.new("L", (3, 3))
        image.putdata([0, 10, 20] * 3)
        scores = DetailScorer().score(image)
        self.assertEqual(scores.edge_strength, 10)
        self.assertEqual(scores.laplacian_variance, 0)
        self.assertEqual(scores.fine_scale_variation, 0)
        self.assertAlmostEqual(scores.contrast, (200 / 3) ** 0.5)

    def test_signed_laplacian_from_rgb_file(self):
        image = Image.new("RGB", (4, 3))
        image.putpixel((1, 1), (100, 100, 100))
        with TemporaryDirectory() as directory:
            path = Path(directory) / "impulse.png"
            image.save(path)
            scores = DetailScorer().score(path)
        # The two interior pixels have Laplacians -400 and +100.
        self.assertEqual(scores.laplacian_variance, 62500)
        self.assertEqual(scores.fine_scale_variation, 250)

    def test_small_image(self):
        with self.assertRaisesRegex(ValueError, "3x3"):
            DetailScorer().score(Image.new("L", (4, 2)))


class ClipScorerTests(unittest.TestCase):
    def test_missing_torch_explains_profile_choices(self):
        with patch.dict(sys.modules, {"torch": None}):
            with self.assertRaisesRegex(ImportError, "rocm.*cuda"):
                ClipScorer()

    def test_score_returns_one_score_per_candidate(self):
        scorer = object.__new__(ClipScorer)
        scorer.embed = Mock(
            side_effect=[np.array([1.0, 0.0]), np.array([0.0, 1.0])]
        )

        scores = scorer.score(np.array([1.0, 0.0]), ["a.png", "b.png"])

        self.assertEqual(scores, [1.0, 0.0])
        scorer.embed.assert_has_calls([call("a.png"), call("b.png")])


class DepthMapScorerTests(unittest.TestCase):
    def test_score_returns_reference_relative_percentages(self):
        reference = Image.new("F", (2, 1))
        reference.putdata([2.0, 4.0])
        candidate = Image.new("F", (2, 1))
        candidate.putdata([2.0, 1.0])
        identical = reference.copy()
        very_different = Image.new("F", (2, 1))
        very_different.putdata([2.0, 10.0])

        scores = DepthMapScorer().score(
            reference, [candidate, identical, very_different]
        )

        self.assertEqual(scores, [50.0, 100.0, 0.0])

    def test_score_rejects_mismatched_dimensions(self):
        reference = Image.new("L", (2, 1))
        candidate = Image.new("L", (1, 1))

        with self.assertRaisesRegex(ValueError, "dimensions must match"):
            DepthMapScorer().score(reference, [candidate])


class LLMSemanticScorerTests(unittest.TestCase):
    def test_score_uses_same_seed_and_embeds_descriptions(self):
        llm = MagicMock()
        engine = llm.LLMEngine.return_value.__aenter__.return_value
        descriptions = ["reference", "matching", "different"]
        engine.generate = AsyncMock(side_effect=descriptions)
        engine.embed = AsyncMock(side_effect=[[2, 0], [3, 0], [0, 1]])

        with (
            patch.dict(
                "os.environ",
                {
                    "SD_INSTRUMENTS_LLM_VISION_MODEL": "vision",
                    "SD_INSTRUMENTS_LLM_EMBEDDING_MODEL": "embedding",
                },
            ),
            patch.dict(sys.modules, {"llm": llm}),
        ):
            scorer = LLMSemanticScorer(seed=42)
            scores = scorer.score(
                Image.new("RGB", (1, 1)),
                ["a.png", "b.png"],
            )

        self.assertEqual(scores, [1.0, 0.0])
        self.assertEqual(engine.generate.await_count, 3)
        for request in engine.generate.await_args_list:
            self.assertEqual(request.kwargs["seed"], 42)
            self.assertEqual(request.kwargs["model"], "vision")
        self.assertEqual(engine.generate.await_args.kwargs["files"], ["b.png"])
        self.assertEqual(
            engine.embed.await_args_list,
            [call(text, model="embedding") for text in descriptions],
        )

    def test_missing_model_environment_is_reported(self):
        with (
            patch.dict("os.environ", {}, clear=True),
            patch.dict(sys.modules, {"llm": MagicMock()}),
            self.assertRaisesRegex(ValueError, "SD_INSTRUMENTS_LLM_VISION_MODEL"),
        ):
            LLMSemanticScorer()


if __name__ == "__main__":
    unittest.main()
