"""Conventional GP prediction and latent posterior uncertainty."""

import numpy as np
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern


def fit_gp(points, values, settings, seed):
    dimensions = points.shape[1]
    for jitter in settings["jitter"]:
        kernel = ConstantKernel(1.0, (1e-3, 1e3)) * Matern(
            np.ones(dimensions), (1e-3, 1e3), nu=2.5
        )
        model = GaussianProcessRegressor(
            kernel=kernel,
            alpha=jitter,
            normalize_y=True,
            n_restarts_optimizer=settings["restarts"],
            random_state=seed,
        )
        try:
            return model.fit(points, values)
        except np.linalg.LinAlgError:
            continue
    raise RuntimeError("GP fitting failed at all configured jitter levels")


def posterior_sd(model, points):
    return model.predict(points, return_std=True)[1]


def observation_weights(source_size, target_size, target_weight=0.2):
    if source_size <= 0 or target_size < 0:
        raise ValueError("Expected a positive source size and nonnegative target size")
    if target_weight is None or target_size == 0:
        return np.full(source_size + target_size, 1 / (source_size + target_size))
    if not 0 < target_weight < 1:
        raise ValueError("Expected target weight strictly between zero and one")
    return np.repeat(
        [(1 - target_weight) / source_size, target_weight / target_size],
        [source_size, target_size],
    )
