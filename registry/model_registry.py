"""Model registry — version, tag, and track model artifacts.

Stores model metadata (training config, eval scores, lineage)
and manages the lifecycle: registered → staged → canary → production → retired.
"""

import logging
import time
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Optional

log = logging.getLogger(__name__)


class ModelStage(str, Enum):
    REGISTERED = "registered"
    STAGED = "staged"
    CANARY = "canary"
    PRODUCTION = "production"
    RETIRED = "retired"


@dataclass
class ModelVersion:
    model_name: str
    version: int
    stage: ModelStage = ModelStage.REGISTERED
    artifact_path: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)
    eval_scores: dict[str, float] = field(default_factory=dict)
    tags: list[str] = field(default_factory=list)
    created_at: str = field(default_factory=lambda: datetime.utcnow().isoformat())
    promoted_at: Optional[str] = None
    training_config: dict[str, Any] = field(default_factory=dict)

    @property
    def id(self) -> str:
        return f"{self.model_name}:{self.version}"


@dataclass
class RegistryEvent:
    model_id: str
    action: str  # register, promote, demote, retire, tag
    from_stage: Optional[str] = None
    to_stage: Optional[str] = None
    timestamp: str = field(default_factory=lambda: datetime.utcnow().isoformat())
    details: dict[str, Any] = field(default_factory=dict)


class ModelRegistry:
    """Model version management with stage-based lifecycle."""

    def __init__(self):
        self._models: dict[str, list[ModelVersion]] = {}
        self._events: list[RegistryEvent] = []

    def register(self, model_name: str, artifact_path: str,
                 metadata: dict = None, eval_scores: dict = None,
                 training_config: dict = None, tags: list[str] = None) -> ModelVersion:
        versions = self._models.setdefault(model_name, [])
        version_num = len(versions) + 1

        mv = ModelVersion(
            model_name=model_name, version=version_num,
            artifact_path=artifact_path,
            metadata=metadata or {}, eval_scores=eval_scores or {},
            training_config=training_config or {},
            tags=tags or [],
        )
        versions.append(mv)
        self._log_event(mv.id, "register", to_stage="registered")
        log.info(f"registered: {mv.id} path={artifact_path}")
        return mv

    def promote(self, model_name: str, version: int,
                to_stage: ModelStage) -> ModelVersion:
        mv = self.get_version(model_name, version)
        if not mv:
            raise ValueError(f"Model not found: {model_name}:{version}")

        # Validate promotion path
        valid_promotions = {
            ModelStage.REGISTERED: [ModelStage.STAGED],
            ModelStage.STAGED: [ModelStage.CANARY],
            ModelStage.CANARY: [ModelStage.PRODUCTION],
            ModelStage.PRODUCTION: [ModelStage.RETIRED],
        }
        allowed = valid_promotions.get(mv.stage, [])
        if to_stage not in allowed:
            raise ValueError(
                f"Cannot promote {mv.id} from {mv.stage.value} to {to_stage.value}. "
                f"Allowed: {[s.value for s in allowed]}"
            )

        old_stage = mv.stage
        mv.stage = to_stage
        mv.promoted_at = datetime.utcnow().isoformat()

        # If promoting to production, demote current production version
        if to_stage == ModelStage.PRODUCTION:
            for other in self._models.get(model_name, []):
                if other.version != version and other.stage == ModelStage.PRODUCTION:
                    other.stage = ModelStage.RETIRED
                    self._log_event(other.id, "auto_retire", old_stage.value, "retired")

        self._log_event(mv.id, "promote", old_stage.value, to_stage.value)
        log.info(f"promoted: {mv.id} {old_stage.value} → {to_stage.value}")
        return mv

    def rollback(self, model_name: str) -> Optional[ModelVersion]:
        """Rollback to the previous production version."""
        versions = self._models.get(model_name, [])
        retired = [v for v in versions if v.stage == ModelStage.RETIRED]
        if not retired:
            log.warning(f"no retired version to rollback to for {model_name}")
            return None

        # Get most recently retired
        retired.sort(key=lambda v: v.promoted_at or "", reverse=True)
        target = retired[0]

        # Retire current production
        current_prod = self.get_production(model_name)
        if current_prod:
            current_prod.stage = ModelStage.RETIRED
            self._log_event(current_prod.id, "rollback_retire")

        target.stage = ModelStage.PRODUCTION
        target.promoted_at = datetime.utcnow().isoformat()
        self._log_event(target.id, "rollback", "retired", "production")
        log.info(f"rollback: {model_name} → {target.id}")
        return target

    def get_version(self, model_name: str, version: int) -> Optional[ModelVersion]:
        versions = self._models.get(model_name, [])
        for v in versions:
            if v.version == version:
                return v
        return None

    def get_production(self, model_name: str) -> Optional[ModelVersion]:
        versions = self._models.get(model_name, [])
        for v in versions:
            if v.stage == ModelStage.PRODUCTION:
                return v
        return None

    def get_latest(self, model_name: str) -> Optional[ModelVersion]:
        versions = self._models.get(model_name, [])
        return versions[-1] if versions else None

    def list_versions(self, model_name: str) -> list[ModelVersion]:
        return self._models.get(model_name, [])

    def list_models(self) -> list[str]:
        return list(self._models.keys())

    def tag(self, model_name: str, version: int, tag: str):
        mv = self.get_version(model_name, version)
        if mv and tag not in mv.tags:
            mv.tags.append(tag)
            self._log_event(mv.id, "tag", details={"tag": tag})

    def get_history(self, model_name: str = None) -> list[RegistryEvent]:
        if model_name:
            return [e for e in self._events if model_name in e.model_id]
        return self._events

    def _log_event(self, model_id, action, from_stage=None, to_stage=None, details=None):
        self._events.append(RegistryEvent(
            model_id=model_id, action=action,
            from_stage=from_stage, to_stage=to_stage,
            details=details or {},
        ))

    @property
    def stats(self) -> dict:
        total = sum(len(v) for v in self._models.values())
        in_prod = sum(1 for vs in self._models.values() for v in vs if v.stage == ModelStage.PRODUCTION)
        return {
            "models": len(self._models), "total_versions": total,
            "in_production": in_prod, "events": len(self._events),
        }
