"""Reusable wall-clock timing context and decorator."""

import logging
from collections.abc import Callable
from functools import wraps
from time import perf_counter
from typing import ParamSpec, Self, TypeVar, overload

_LOGGER = logging.getLogger(__name__)
P = ParamSpec("P")
R = TypeVar("R")


class TimingContext:
    """Measure a block's elapsed time and log its completion at INFO level."""

    def __init__(self, label: str) -> None:
        self.label = label
        self.elapsed: float | None = None
        self._started_at: float | None = None

    def __enter__(self) -> Self:
        if self._started_at is not None:
            raise RuntimeError("TimingContext is already running")
        self._started_at = perf_counter()
        self.elapsed = None
        return self

    def __exit__(self, exc_type: type[BaseException] | None, *_: object) -> None:
        if self._started_at is None:
            raise RuntimeError("TimingContext was not started")
        self.elapsed = perf_counter() - self._started_at
        self._started_at = None
        outcome = "failed" if exc_type is not None else "finished"
        _LOGGER.info("%s %s in %.3fs", self.label, outcome, self.elapsed)


@overload
def timed(function: Callable[P, R], /) -> Callable[P, R]: ...


@overload
def timed(
    function: None = None, *, label: str | None = None
) -> Callable[[Callable[P, R]], Callable[P, R]]: ...


def timed(
    function: Callable[P, R] | None = None, *, label: str | None = None
) -> Callable[P, R] | Callable[[Callable[P, R]], Callable[P, R]]:
    """Log a function's elapsed time while preserving its result and exceptions."""

    def decorate(target: Callable[P, R]) -> Callable[P, R]:
        name = label if label is not None else target.__qualname__

        @wraps(target)
        def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
            with TimingContext(name):
                return target(*args, **kwargs)

        return wrapper

    return decorate(function) if function is not None else decorate
