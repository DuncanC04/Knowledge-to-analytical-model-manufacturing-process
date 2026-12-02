"""Normalized domains and partitions by one or two input variables."""

from dataclasses import dataclass
from itertools import combinations

import numpy as np


@dataclass(frozen=True)
class Bounds:
    low: np.ndarray
    high: np.ndarray

    def __post_init__(self):
        if (
            self.low.ndim != 1
            or self.low.shape != self.high.shape
            or not np.isfinite([self.low, self.high]).all()
            or not np.all(self.low < self.high)
        ):
            raise ValueError("Expected finite, nondegenerate input bounds")

    def normalize(self, points):
        return (np.asarray(points) - self.low) / (self.high - self.low)

    def physical(self, points):
        return self.low + np.asarray(points) * (self.high - self.low)


@dataclass(frozen=True)
class Scenario:
    identifier: str
    axes: tuple[int, ...]
    shift: str
    low: float
    high: float

    def __post_init__(self):
        if len(self.axes) not in (1, 2) or not 0 <= self.low < self.high <= 1:
            raise ValueError("Expected one or two axes and a nonempty interval in [0, 1]")

    def score(self, points):
        return np.asarray(points)[..., self.axes].mean(axis=-1)

    def target(self, points):
        scores = self.score(points)
        return (scores >= self.low) & (scores <= self.high)

    @property
    def target_volume(self):
        if len(self.axes) == 1:
            return self.high - self.low

        def cdf(score):
            return 2 * score**2 if score <= 0.5 else 1 - 2 * (1 - score) ** 2

        return cdf(self.high) - cdf(self.low)


def scenarios(inputs, intervals):
    names = tuple(inputs)
    for size in (1, 2):
        for axes in combinations(range(len(names)), size):
            variables = "-".join(names[axis] for axis in axes)
            for shift, (low, high) in intervals.items():
                yield Scenario(f"{variables}-{shift}", axes, shift, low, high)
