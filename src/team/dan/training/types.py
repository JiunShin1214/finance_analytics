"""Boundary types for dynamic team configs, numeric arrays and model backends."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Literal, Protocol, TypeAlias

import pandas as pd
from numpy.typing import NDArray

Array: TypeAlias = NDArray[Any]
Record: TypeAlias = dict[str, Any]
Config: TypeAlias = dict[str, Any]
Prepared: TypeAlias = dict[str, Any]
Masks: TypeAlias = Mapping[str, Array | pd.Series]
Device: TypeAlias = Literal["cpu", "cuda"]
FitResult: TypeAlias = tuple[Array, Array, Record]


class Scorer(Protocol):
    def score(self, scores: Array) -> tuple[float, int]: ...


class FitPredictor(Protocol):
    def __call__(
        self,
        x: Array,
        y: Array,
        inner_x: Array,
        out_x: Array,
        params: Record,
        settings: Config,
        device: Device,
        epochs: int,
        **kwargs: Any,
    ) -> FitResult: ...
