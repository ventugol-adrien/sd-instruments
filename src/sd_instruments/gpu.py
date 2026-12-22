"""Single-stream CUDA/ROCm event timing for synchronous inference."""

from collections import Counter
from collections.abc import Callable
from contextlib import nullcontext
from contextvars import ContextVar, Token
from dataclasses import dataclass
from functools import wraps
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from torch import Event


@dataclass
class _Span:
    label: str
    parent: str | None
    start: "Event"
    end: "Event"


_capture: ContextVar[list[_Span] | None] = ContextVar("gpu_capture", default=None)
_parent: ContextVar[str | None] = ContextVar("gpu_parent", default=None)


class _Range:
    def __init__(self, spans: list[_Span], label: str):
        try:
            import torch
        except ModuleNotFoundError as error:
            if error.name != "torch":
                raise
            raise ImportError(
                "GPUProfile requires the 'rocm' or 'cuda' extra of sd-instruments"
            ) from error

        self.spans = spans
        self.span = _Span(
            label, _parent.get(),
            torch.Event(device="cuda", enable_timing=True),
            torch.Event(device="cuda", enable_timing=True),
        )
        self.token: Token[str | None]

    def __enter__(self) -> None:
        self.span.start.record()
        self.spans.append(self.span)
        self.token = _parent.set(self.span.label)

    def __exit__(self, *_: object) -> None:
        _parent.reset(self.token)
        self.span.end.record()


def gpu_range(label: str):
    """Mark a nested range, or do nothing outside a profile."""
    spans = _capture.get()
    return nullcontext() if spans is None else _Range(spans, label)


class GPUProfile:
    """Use as a context or decorator. Synchronize only the final event."""

    def __init__(self, label: str, *, report: Callable[[str], object] = print):
        self.label = label
        self.report = report
        self.root: _Range
        self.token: Token[list[_Span] | None]

    def __call__[**P, R](self, function: Callable[P, R]) -> Callable[P, R]:
        @wraps(function)
        def wrapped(*args: P.args, **kwargs: P.kwargs) -> R:
            with GPUProfile(self.label, report=self.report):
                return function(*args, **kwargs)

        return wrapped

    def __enter__(self) -> None:
        if _capture.get() is not None:
            raise RuntimeError("Use gpu_range inside an active GPU profile")
        self.root = _Range([], self.label)
        self.root.__enter__()
        self.token = _capture.set(self.root.spans)

    def __exit__(self, exc_type: type[BaseException] | None, *args: object) -> None:
        _capture.reset(self.token)
        self.root.__exit__(exc_type, *args)
        if exc_type is None:
            self.report(_summary(self.label, self.root.spans))


def _summary(label: str, spans: list[_Span]) -> str:
    spans[0].end.synchronize()
    calls = Counter(span.label for span in spans)
    total: Counter[str] = Counter()
    own: Counter[str] = Counter()
    for span in spans:
        ms = span.start.elapsed_time(span.end)
        total[span.label] += ms
        own[span.label] += ms
        if span.parent is not None:
            own[span.parent] -= ms
    rows = [
        f"{name} calls={calls[name]} self_ms={ms:.3f} total_ms={total[name]:.3f}"
        for name, ms in own.most_common()
    ]
    return f"GPU profile {label}: " + "; ".join(rows)
