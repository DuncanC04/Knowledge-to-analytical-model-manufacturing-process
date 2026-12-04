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


