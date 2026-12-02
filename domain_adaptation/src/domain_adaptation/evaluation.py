"""Score frozen predictions against private, reproducible evaluation labels."""

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Evaluator:
    designs: dict
    label_query: object
    normalization: float
    _labels: dict = field(default_factory=dict, init=False)

    def evaluate(self, predict, observed_points):
        observed = {tuple(point) for point in observed_points}
        metrics = {}
        for region, points in self.designs.items():
            if region not in self._labels:
                self._labels[region] = self.label_query(points)
            keep = np.array([tuple(point) not in observed for point in points], dtype=bool)
            x, actual = points[keep], self._labels[region][keep]
            if not len(actual):
                raise ValueError(f"No evaluation points remain for {region}")
            predicted = np.asarray(predict(x), dtype=float)
            if predicted.shape != actual.shape or not np.isfinite(predicted).all():
                raise ValueError(f"Invalid predictions for {region}")
            errors = predicted - actual
            mse = np.mean(errors**2)
            rmse = float(np.sqrt(mse))
            variance = np.var(actual)
            metrics.update(
                {
                    f"rmse_{region}": rmse,
                    f"mae_{region}": float(np.mean(np.abs(errors))),
                    f"r2_{region}": float(1 - mse / variance) if variance > 0 else None,
                    f"nrmse_{region}": rmse / self.normalization
                    if self.normalization > 1e-12
                    else None,
                }
            )
        return metrics
