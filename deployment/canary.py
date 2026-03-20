"""Canary deployment manager.

Routes a percentage of traffic to the new model version while
monitoring quality metrics. Auto-promotes if metrics hold,
auto-rolls-back if metrics degrade.
"""

import logging
import random
from dataclasses import dataclass, field
from typing import Any, Optional

log = logging.getLogger(__name__)


@dataclass
class CanaryConfig:
    initial_traffic_pct: float = 10.0
    promote_after_requests: int = 100
    rollback_threshold: dict[str, float] = field(default_factory=lambda: {
        "tone_score": 0.85,
        "latency_p95_ms": 500,
    })


@dataclass
class CanaryState:
    model_name: str
    control_version: int
    canary_version: int
    traffic_pct: float
    requests_served: int = 0
    control_scores: list[float] = field(default_factory=list)
    canary_scores: list[float] = field(default_factory=list)
    status: str = "running"  # running, promoted, rolled_back


class CanaryDeployer:
    """Manages canary deployments with traffic splitting."""

    def __init__(self, config: CanaryConfig = None):
        self.config = config or CanaryConfig()
        self._deployments: dict[str, CanaryState] = {}

    def start_canary(self, model_name: str, control_version: int,
                     canary_version: int) -> CanaryState:
        state = CanaryState(
            model_name=model_name,
            control_version=control_version,
            canary_version=canary_version,
            traffic_pct=self.config.initial_traffic_pct,
        )
        self._deployments[model_name] = state
        log.info(f"canary started: {model_name} v{control_version} vs v{canary_version} ({state.traffic_pct}% traffic)")
        return state

    def route_request(self, model_name: str) -> int:
        """Route a request to either control or canary version."""
        state = self._deployments.get(model_name)
        if not state or state.status != "running":
            return state.control_version if state else 0

        state.requests_served += 1
        if random.random() * 100 < state.traffic_pct:
            return state.canary_version
        return state.control_version

    def record_metric(self, model_name: str, version: int, score: float):
        """Record a quality metric for a served request."""
        state = self._deployments.get(model_name)
        if not state:
            return

        if version == state.canary_version:
            state.canary_scores.append(score)
        else:
            state.control_scores.append(score)

        # Check if we should auto-promote or rollback
        if state.requests_served >= self.config.promote_after_requests:
            self._evaluate_canary(state)

    def _evaluate_canary(self, state: CanaryState):
        if not state.canary_scores or not state.control_scores:
            return

        canary_avg = sum(state.canary_scores) / len(state.canary_scores)
        control_avg = sum(state.control_scores) / len(state.control_scores)

        # Check against rollback thresholds
        tone_threshold = self.config.rollback_threshold.get("tone_score", 0)
        if canary_avg < tone_threshold and canary_avg < control_avg:
            state.status = "rolled_back"
            log.warning(f"CANARY ROLLED BACK: {state.model_name} v{state.canary_version} "
                        f"(canary={canary_avg:.3f} < threshold={tone_threshold})")
            return

        # Canary is performing well — promote
        if canary_avg >= control_avg * 0.95:  # Within 5% of control
            state.status = "promoted"
            log.info(f"CANARY PROMOTED: {state.model_name} v{state.canary_version} "
                     f"(canary={canary_avg:.3f} vs control={control_avg:.3f})")

    def get_state(self, model_name: str) -> Optional[CanaryState]:
        return self._deployments.get(model_name)

    def get_comparison(self, model_name: str) -> dict[str, Any]:
        state = self._deployments.get(model_name)
        if not state:
            return {}

        c_avg = sum(state.control_scores) / len(state.control_scores) if state.control_scores else 0
        t_avg = sum(state.canary_scores) / len(state.canary_scores) if state.canary_scores else 0
        lift = ((t_avg - c_avg) / c_avg * 100) if c_avg > 0 else 0

        return {
            "model": model_name,
            "control": {"version": state.control_version, "avg_score": round(c_avg, 4), "n": len(state.control_scores)},
            "canary": {"version": state.canary_version, "avg_score": round(t_avg, 4), "n": len(state.canary_scores)},
            "lift_pct": round(lift, 2),
            "status": state.status,
            "total_requests": state.requests_served,
        }
