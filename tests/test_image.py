import sys
import unittest
from unittest.mock import AsyncMock, MagicMock, Mock, call, patch

import torch
from PIL import Image

from sd_instruments.image import ClipScorer, DepthMapScorer, LLMSemanticScorer


class ClipScorerTests(unittest.TestCase):
    def test_score_returns_one_score_per_candidate(self):
        scorer = object.__new__(ClipScorer)
        scorer.embed = Mock(
            side_effect=[torch.tensor([1.0, 0.0]), torch.tensor([0.0, 1.0])]
        )

        scores = scorer.score(torch.tensor([1.0, 0.0]), ["a.png", "b.png"])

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
