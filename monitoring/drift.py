"""Drift detection for production models.

Monitors input distribution and output quality metrics over time.
Uses Population Stability Index (PSI) and simple mean-shift detection
to flag when a model's behavior has changed significantly.
"""

import math
import logging
from collections import deque
from dataclasses import dataclass, field
from typing import Optional

log = logging.getLogger(__name__)


@dataclass
class DriftAlert:
    metric: str
    baseline_mean: float
    current_mean: float
    drift_magnitude: float
    psi: Optional[float] = None
    drifted: bool = False
    action: str = "OK"


class DriftDetector:
    """Detects quality drift by comparing recent metrics against a baseline window."""

    def __init__(self, baseline_window: int = 500, recent_window: int = 100,
                 threshold: float = 0.1, psi_threshold: float = 0.2):
        self.baseline_window = baseline_window
        self.recent_window = recent_window
        self.threshold = threshold
        self.psi_threshold = psi_threshold
        self._metrics: dict[str, deque] = {}

    def record(self, metric: str, value: float):
        self._metrics.setdefault(metric, deque(maxlen=self.baseline_window + self.recent_window))
        self._metrics[metric].append(value)

    def check(self, metric: str) -> DriftAlert:
        values = list(self._metrics.get(metric, []))
        if len(values) < self.baseline_window + self.recent_window:
            return DriftAlert(metric=metric, baseline_mean=0, current_mean=0,
                              drift_magnitude=0, action="INSUFFICIENT_DATA")

        baseline = values[:self.baseline_window]
        recent = values[-self.recent_window:]

        b_mean = sum(baseline) / len(baseline)
        r_mean = sum(recent) / len(recent)
        drift_mag = b_mean - r_mean

        # PSI calculation (simplified with 10 bins)
        psi = self._compute_psi(baseline, recent, bins=10)

        drifted = abs(drift_mag) > self.threshold or (psi is not None and psi > self.psi_threshold)
        action = "RETRAIN" if drifted else "OK"

        if drifted:
            log.warning(f"DRIFT: {metric} baseline={b_mean:.4f} recent={r_mean:.4f} psi={psi:.4f}")

        return DriftAlert(
            metric=metric, baseline_mean=round(b_mean, 4),
            current_mean=round(r_mean, 4),
            drift_magnitude=round(drift_mag, 4),
            psi=round(psi, 4) if psi is not None else None,
            drifted=drifted, action=action,
        )

    def check_all(self) -> list[DriftAlert]:
        return [self.check(m) for m in self._metrics]

    @staticmethod
    def _compute_psi(baseline: list[float], recent: list[float], bins: int = 10) -> Optional[float]:
        """Population Stability Index — measures distribution shift."""
        if not baseline or not recent:
            return None

        all_vals = baseline + recent
        min_v, max_v = min(all_vals), max(all_vals)
        if min_v == max_v:
            return 0.0

        bin_width = (max_v - min_v) / bins
        eps = 1e-6

        def bin_proportions(values):
            counts = [0] * bins
            for v in values:
                idx = min(int((v - min_v) / bin_width), bins - 1)
                counts[idx] += 1
            total = len(values)
            return [(c / total) + eps for c in counts]

        b_props = bin_proportions(baseline)
        r_props = bin_proportions(recent)

        psi = sum(
            (r - b) * math.log(r / b)
            for b, r in zip(b_props, r_props)
        )
        return psi
