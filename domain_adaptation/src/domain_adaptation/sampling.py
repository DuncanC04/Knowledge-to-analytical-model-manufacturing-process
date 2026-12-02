"""Reproducible, independent designs in normalized coordinates."""

import numpy as np
from scipy.stats import qmc


def sobol_sample(dimensions, count, seed, accept, *, excludes=None):
    if count < 0:
        raise ValueError("Sample size must be nonnegative")
    if count == 0:
        return np.empty((0, dimensions))
    generator = qmc.Sobol(dimensions, scramble=True, seed=seed)
    selected = []
    seen = set() if excludes is None else {tuple(point) for point in excludes}
    for _ in range(1024):
        block = generator.random(256)
        for point in block[accept(block)]:
            key = tuple(point)
            if key in seen:
                continue
            selected.append(point)
            seen.add(key)
            if len(selected) == count:
                return np.asarray(selected)
    raise ValueError("Sobol rejection sampling could not fill the requested design")


def source_design(scenario, dimensions, size, original_size, generation_seed, coverage_seed):
    if size < original_size:
        raise ValueError("A source design must include the full generation dataset")

    def source(points):
        return ~scenario.target(points)

    original = sobol_sample(dimensions, original_size, generation_seed, source)
    if size == original_size:
        return original
    extra = sobol_sample(
        dimensions, size - original_size, coverage_seed, source, excludes=original
    )
    return np.concatenate((original, extra))


def evaluation_designs(scenario, dimensions, sizes, seed):
    def everything(points):
        return np.ones(len(points), dtype=bool)

    def source(points):
        return ~scenario.target(points)

    masks = {"overall": everything, "source": source, "target": scenario.target}
    streams = np.random.SeedSequence(seed).spawn(len(masks))
    return {
        name: sobol_sample(dimensions, sizes[f"{name}_points"], np.random.default_rng(stream), mask)
        for (name, mask), stream in zip(masks.items(), streams, strict=True)
    }
