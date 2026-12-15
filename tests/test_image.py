from types import SimpleNamespace
import unittest
from unittest.mock import Mock, call, patch
from types import SimpleNamespace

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
        vision_model = Mock(
            prompt=Mock(
                side_effect=[
                    Mock(text=Mock(return_value="reference description")),
                    Mock(text=Mock(return_value="matching description")),
                    Mock(text=Mock(return_value="different description")),
                ]
            )
        )
        embedding_model = Mock(
            embed=Mock(
                side_effect=[
                    [1.0, 0.0],
                    [1.0, 0.0],
                    [0.0, 1.0],
                ]
            )
        )
        llm = SimpleNamespace(
            get_model=Mock(return_value=vision_model),
            get_embedding_model=Mock(return_value=embedding_model),
            Attachment=Mock(side_effect=lambda **kwargs: kwargs),
        )

        with (
            patch.dict(
                "os.environ",
                {
                    "SD_INSTRUMENTS_LLM_VISION_MODEL": "vision",
                    "SD_INSTRUMENTS_LLM_EMBEDDING_MODEL": "embedding",
                },
            ),
            patch("sd_instruments.image.import_module", return_value=llm),
        ):
            scorer = LLMSemanticScorer(seed=42)
            scores = scorer.score(
                Image.new("RGB", (1, 1)),
                [Image.new("RGB", (1, 1)), Image.new("RGB", (1, 1))],
            )

        self.assertEqual(scores, [1.0, 0.0])
        self.assertEqual(vision_model.prompt.call_count, 3)
        self.assertTrue(
            all(
                prompt.kwargs["options"] == {"seed": 42}
                for prompt in vision_model.prompt.call_args_list
            )
        )
        self.assertEqual(embedding_model.embed.call_count, 3)

    def test_missing_model_environment_is_reported(self):
        llm = SimpleNamespace()
        with (
            patch.dict("os.environ", {}, clear=True),
            patch("sd_instruments.image.import_module", return_value=llm),
            self.assertRaisesRegex(ValueError, "SD_INSTRUMENTS_LLM_VISION_MODEL"),
        ):
            LLMSemanticScorer()


if __name__ == "__main__":
    unittest.main()
