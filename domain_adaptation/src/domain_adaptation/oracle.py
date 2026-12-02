"""Reproduce the legacy continuous oracle and account for each query purpose."""

from collections import Counter
from hashlib import file_digest
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import RBFInterpolator
from sklearn.preprocessing import StandardScaler

from .domains import Bounds


class Oracle:
    def __init__(self, workbook: Path, inputs: dict, outputs: dict, settings: dict):
        with workbook.open("rb") as stream:
            self.dataset_id = file_digest(stream, "sha256").hexdigest()
        data = pd.read_excel(workbook)
        x = data[list(inputs.values())].to_numpy(dtype=float)
        y = data[list(outputs.values())].to_numpy(dtype=float)
        if not np.isfinite(x).all() or not np.isfinite(y).all():
            raise ValueError("The oracle workbook must have finite observations")
        self.bounds = Bounds(x.min(axis=0), x.max(axis=0))
        self.outputs = dict(outputs)
        self.query_counts = Counter()
        self._scaler = StandardScaler().fit(x)
        scaled = self._scaler.transform(x)
        self._predictors = {
            output: RBFInterpolator(scaled, y[:, index], **settings)
            for index, output in enumerate(outputs)
        }

    def _query(self, points, output, purpose):
        points = np.asarray(points, dtype=float)
        if (
            points.ndim != 2
            or points.shape[1] != self.bounds.low.size
            or not np.isfinite(points).all()
            or np.any((points < 0) | (points > 1))
        ):
            raise ValueError("Oracle queries require feasible normalized points")
        values = self._predictors[output](
            self._scaler.transform(self.bounds.physical(points))
        )
        self.query_counts[purpose, output] += len(points)
        return values

    def observe_source(self, points, output):
        return self._query(points, output, "source")

    def observe_target(self, points, output, scenario):
        if not scenario.target(points).all():
            raise ValueError("Acquired points must belong to the target domain")
        return self._query(points, output, "target")

    def evaluation_observations(self, points, output):
        return self._query(points, output, "evaluation")
