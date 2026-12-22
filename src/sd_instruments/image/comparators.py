"""Reference-relative comparisons and stable, closest-first rankings."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import astuple, dataclass
from typing import TYPE_CHECKING

import numpy as np

from .scorers import (
    BaseScorer, ClipScorer, DepthMapScorer, DetailMetrics, DetailScorer,
    ImageSource, LLMSemanticScorer,
)

if TYPE_CHECKING:
    import torch


@dataclass(frozen=True)
class Comparison[T]:
    image: ImageSource
    reference: T
    candidate: T
    error: float


class Comparator[T](ABC):
    """Compare single-image scores; lower errors indicate closer matches."""

    scorer_type: type[BaseScorer[T]] | None = None

    def __init__(self, scorer: BaseScorer[T] | None = None) -> None:
        if scorer is None:
            if self.scorer_type is None:
                raise TypeError(f"{type(self).__name__} requires a scorer or scorer_type")
            scorer = self.scorer_type()
        self.scorer = scorer

    @abstractmethod
    def distance(self, reference: T, candidate: T) -> float:
        raise NotImplementedError

    def compare(self, reference: ImageSource, *images: ImageSource) -> list[Comparison[T]]:
        baseline, *values = self.scorer.score_many(reference, *images)
        return [
            Comparison(image, baseline, value, self.distance(baseline, value))
            for image, value in zip(images, values, strict=True)
        ]

    def rank(self, reference: ImageSource, *images: ImageSource) -> list[Comparison[T]]:
        return sorted(self.compare(reference, *images), key=lambda result: result.error)

    @abstractmethod
    def display_comparison(self, results: list[Comparison[T]]) -> None:
        raise NotImplementedError

    @abstractmethod
    def display_ranking(self, results: list[Comparison[T]]) -> None:
        raise NotImplementedError


class DetailComparator(Comparator[DetailMetrics]):
    """Compare the four detail metrics by mean absolute percentage error."""

    scorer_type = DetailScorer

    def distance(self, reference: DetailMetrics, candidate: DetailMetrics) -> float:
        errors = [
            abs(value - base) / base if base else float(value != 0)
            for base, value in zip(astuple(reference), astuple(candidate), strict=True)
        ]
        return sum(errors) / len(errors)

    def display_comparison(self, results: list[Comparison[DetailMetrics]]) -> None:
        for result in results:
            print(f"\n{result.image}  (mean error: {result.error:.2%})")
            print(f"{'Metric':<22} {'Reference':>12} {'Candidate':>12} {'Diff':>12}")
            print("-" * 61)
            for label, base, value in zip(
                DetailScorer.labels, astuple(result.reference), astuple(result.candidate), strict=True
            ):
                print(f"{label:<22} {base:>12,.2f} {value:>12,.2f} {value - base:>+12,.2f}")

    def display_ranking(self, results: list[Comparison[DetailMetrics]]) -> None:
        print(f"{'Rank':>4}  {'Mean error':>10}  Candidate")
        for index, result in enumerate(results, start=1):
            print(f"{index:>4}  {result.error:>10.2%}  {result.image}")


class _SimilarityComparator[T](Comparator[T]):
    def format_similarity(self, error: float) -> str:
        return f"{1 - error:.4f}"

    def display_comparison(self, results: list[Comparison[T]]) -> None:
        print(f"{'Similarity':>10}  Candidate")
        for result in results:
            print(f"{self.format_similarity(result.error):>10}  {result.image}")

    def display_ranking(self, results: list[Comparison[T]]) -> None:
        print(f"{'Rank':>4}  {'Similarity':>10}  Candidate")
        for index, result in enumerate(results, start=1):
            print(f"{index:>4}  {self.format_similarity(result.error):>10}  {result.image}")


class ClipComparator(_SimilarityComparator["torch.Tensor"]):
    """Compare normalized CLIP embeddings by cosine similarity."""

    scorer_type = ClipScorer

    def distance(self, reference: torch.Tensor, candidate: torch.Tensor) -> float:
        return 1.0 - (reference @ candidate).item()


class LLMSemanticComparator(_SimilarityComparator[np.ndarray]):
    """Compare normalized description embeddings by cosine similarity."""

    scorer_type = LLMSemanticScorer

    def distance(self, reference: np.ndarray, candidate: np.ndarray) -> float:
        return 1.0 - (reference @ candidate).item()


class DepthMapComparator(_SimilarityComparator[np.ndarray]):
    """Compare depth maps by reference-relative mean absolute error."""

    scorer_type = DepthMapScorer

    def distance(self, reference: np.ndarray, candidate: np.ndarray) -> float:
        if candidate.shape != reference.shape:
            raise ValueError(
                f"Depth map dimensions must match: reference is {reference.shape}, "
                f"candidate is {candidate.shape}"
            )
        scale = np.abs(reference).mean().item()
        error = np.abs(reference - candidate).mean().item()
        return min(1.0, error / scale) if scale else float(error != 0)

    def format_similarity(self, error: float) -> str:
        return f"{1 - error:.2%}"
