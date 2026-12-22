import sys
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import AsyncMock, MagicMock, Mock, call, patch

import numpy as np
from PIL import Image

from sd_instruments import image as image_api
from sd_instruments.cli import compare, rank, score
from sd_instruments.image import (
    ClipComparator, ClipScorer, DepthMapComparator, DepthMapScorer, DetailComparator,
    DetailMetrics, DetailScorer, LLMSemanticComparator, LLMSemanticScorer,
)


class ImageCommandTests(unittest.TestCase):
    def test_package_exports_and_candidate_order(self):
        class ExampleScorer(DetailScorer):
            command = "example"

        class ExampleComparator(DetailComparator):
            scorer_type = ExampleScorer

        with (
            TemporaryDirectory() as directory,
            patch.object(image_api, "SCORERS", (ExampleScorer,)),
            patch.object(image_api, "COMPARATORS", (ExampleComparator,)),
        ):
            ref, far, close = [Path(directory) / f"{name}.png" for name in ("ref", "far", "close")]
            image = Image.new("L", (5, 5))
            image.save(ref)
            image.save(close)
            image.putpixel((2, 2), 200)
            image.save(far)

            def run(command, *paths):
                argv = [command.__name__, "example", *map(str, paths)]
                with patch.object(sys, "argv", argv), redirect_stdout(StringIO()) as output:
                    command()
                return output.getvalue()

            self.assertIn("Edge strength", run(score, ref))
            table = run(compare, ref, far, close)
            self.assertLess(table.index("far.png"), table.index("close.png"))
            table = run(rank, ref, far, close)
            self.assertLess(table.index("close.png"), table.index("far.png"))


class DetailComparatorTests(unittest.TestCase):
    def test_default_scorer_is_per_instance_and_can_be_overridden(self):
        first = DetailComparator()
        self.assertIsInstance(first.scorer, DetailScorer)
        self.assertIsNot(first.scorer, DetailComparator().scorer)
        self.assertIs(DetailComparator(scorer=first.scorer).scorer, first.scorer)

    def test_rank_preserves_ties_and_scores_reference_once(self):
        comparator = DetailComparator()
        baseline = DetailMetrics(10, 100, 5, 50)
        with patch.object(comparator.scorer, "score", side_effect=[
            baseline, DetailMetrics(12, 90, 5, 45), baseline, baseline,
        ]) as measure:
            results = comparator.rank("ref", "far", "match", "tie")
        self.assertEqual(measure.call_args_list, [call("ref"), call("far"), call("match"), call("tie")])
        self.assertEqual([r.image for r in results], ["match", "tie", "far"])
        self.assertAlmostEqual(results[-1].error, 0.10)

    def test_zero_reference_metrics(self):
        blank = Image.new("L", (4, 4))
        textured = blank.copy()
        textured.putpixel((1, 1), 255)
        results = DetailComparator().compare(blank, textured, blank)
        self.assertEqual([r.error for r in results], [1, 0])


class DetailScorerTests(unittest.TestCase):
    def test_score_cli_prints_aligned_metrics(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "test image.png"
            image = Image.new("L", (4, 3))
            image.putpixel((1, 1), 100)
            image.save(path)
            with patch.object(sys, "argv", ["score", "detail", str(path)]), redirect_stdout(StringIO()) as output:
                score()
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

    def test_clip_uses_one_embedding_per_image(self):
        scorer = object.__new__(ClipScorer)
        scorer.embed = Mock(
            side_effect=[np.array([1.0, 0.0]), np.array([1.0, 0.0]), np.array([0.0, 1.0])]
        )

        results = ClipComparator(scorer).compare("ref.png", "a.png", "b.png")

        self.assertEqual([result.error for result in results], [0.0, 1.0])
        self.assertEqual(scorer.embed.call_args_list, [call("ref.png"), call("a.png"), call("b.png")])


class DepthMapScorerTests(unittest.TestCase):
    def test_score_returns_reference_relative_percentages(self):
        reference = Image.new("F", (2, 1))
        reference.putdata([2.0, 4.0])
        candidate = Image.new("F", (2, 1))
        candidate.putdata([2.0, 1.0])
        identical = reference.copy()
        very_different = Image.new("F", (2, 1))
        very_different.putdata([2.0, 10.0])

        np.testing.assert_array_equal(DepthMapScorer().score(reference), [[2.0, 4.0]])
        results = DepthMapComparator().compare(reference, candidate, identical, very_different)

        self.assertEqual([result.error for result in results], [0.5, 0.0, 1.0])

    def test_score_rejects_mismatched_dimensions(self):
        reference = Image.new("L", (2, 1))
        candidate = Image.new("L", (1, 1))

        with self.assertRaisesRegex(ValueError, "dimensions must match"):
            DepthMapComparator().compare(reference, candidate)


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
            results = LLMSemanticComparator(scorer).compare(
                Image.new("RGB", (1, 1)),
                "a.png", "b.png",
            )

        self.assertEqual([result.error for result in results], [0.0, 1.0])
        llm.LLMEngine.assert_called_once_with()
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
