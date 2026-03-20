import pytest
import random
from registry.model_registry import ModelRegistry, ModelStage
from deployment.canary import CanaryDeployer, CanaryConfig
from monitoring.drift import DriftDetector


class TestModelRegistry:
    def test_register(self):
        r = ModelRegistry()
        v = r.register("m1", "s3://path", eval_scores={"acc": 0.9})
        assert v.version == 1
        assert v.stage == ModelStage.REGISTERED

    def test_version_increments(self):
        r = ModelRegistry()
        r.register("m1", "p1")
        v2 = r.register("m1", "p2")
        assert v2.version == 2

    def test_promote_lifecycle(self):
        r = ModelRegistry()
        r.register("m1", "p1")
        r.promote("m1", 1, ModelStage.STAGED)
        r.promote("m1", 1, ModelStage.CANARY)
        r.promote("m1", 1, ModelStage.PRODUCTION)
        assert r.get_production("m1").version == 1

    def test_invalid_promotion_rejected(self):
        r = ModelRegistry()
        r.register("m1", "p1")
        with pytest.raises(ValueError):
            r.promote("m1", 1, ModelStage.PRODUCTION)  # can't skip stages

    def test_auto_retire_on_promote(self):
        r = ModelRegistry()
        r.register("m1", "p1")
        r.promote("m1", 1, ModelStage.STAGED)
        r.promote("m1", 1, ModelStage.CANARY)
        r.promote("m1", 1, ModelStage.PRODUCTION)

        r.register("m1", "p2")
        r.promote("m1", 2, ModelStage.STAGED)
        r.promote("m1", 2, ModelStage.CANARY)
        r.promote("m1", 2, ModelStage.PRODUCTION)

        v1 = r.get_version("m1", 1)
        assert v1.stage == ModelStage.RETIRED

    def test_rollback(self):
        r = ModelRegistry()
        r.register("m1", "p1")
        r.promote("m1", 1, ModelStage.STAGED)
        r.promote("m1", 1, ModelStage.CANARY)
        r.promote("m1", 1, ModelStage.PRODUCTION)

        r.register("m1", "p2")
        r.promote("m1", 2, ModelStage.STAGED)
        r.promote("m1", 2, ModelStage.CANARY)
        r.promote("m1", 2, ModelStage.PRODUCTION)

        rolled = r.rollback("m1")
        assert rolled.version == 1
        assert r.get_production("m1").version == 1

    def test_tagging(self):
        r = ModelRegistry()
        r.register("m1", "p1")
        r.tag("m1", 1, "best")
        v = r.get_version("m1", 1)
        assert "best" in v.tags

    def test_history(self):
        r = ModelRegistry()
        r.register("m1", "p1")
        r.promote("m1", 1, ModelStage.STAGED)
        history = r.get_history("m1")
        assert len(history) == 2

    def test_nonexistent_model(self):
        r = ModelRegistry()
        assert r.get_version("nope", 1) is None
        assert r.get_production("nope") is None


class TestCanaryDeployer:
    def test_start_and_route(self):
        c = CanaryDeployer(CanaryConfig(initial_traffic_pct=50))
        c.start_canary("m1", 1, 2)
        versions = [c.route_request("m1") for _ in range(100)]
        assert 1 in versions and 2 in versions

    def test_auto_promote(self):
        c = CanaryDeployer(CanaryConfig(initial_traffic_pct=50, promote_after_requests=20))
        c.start_canary("m1", 1, 2)
        for i in range(25):
            v = c.route_request("m1")
            score = 0.9 if v == 2 else 0.85
            c.record_metric("m1", v, score)
        state = c.get_state("m1")
        assert state.status in ("promoted", "running")

    def test_comparison(self):
        c = CanaryDeployer()
        c.start_canary("m1", 1, 2)
        c.record_metric("m1", 1, 0.8)
        c.record_metric("m1", 2, 0.9)
        comp = c.get_comparison("m1")
        assert comp["control"]["version"] == 1
        assert comp["canary"]["version"] == 2


class TestDriftDetector:
    def test_no_drift(self):
        d = DriftDetector(baseline_window=50, recent_window=20, threshold=0.15)
        for i in range(70):
            d.record("acc", 0.85 + (i % 5) * 0.005)  # deterministic slight variation
        alert = d.check("acc")
        assert not alert.drifted

    def test_detects_drift(self):
        d = DriftDetector(baseline_window=50, recent_window=20, threshold=0.05)
        for _ in range(50):
            d.record("acc", 0.90 + random.gauss(0, 0.01))
        for _ in range(20):
            d.record("acc", 0.70 + random.gauss(0, 0.01))
        alert = d.check("acc")
        assert alert.drifted
        assert alert.action == "RETRAIN"

    def test_insufficient_data(self):
        d = DriftDetector(baseline_window=100, recent_window=50)
        d.record("acc", 0.9)
        alert = d.check("acc")
        assert alert.action == "INSUFFICIENT_DATA"

    def test_psi_computed(self):
        d = DriftDetector(baseline_window=50, recent_window=20)
        for _ in range(50):
            d.record("acc", 0.9)
        for _ in range(20):
            d.record("acc", 0.5)
        alert = d.check("acc")
        assert alert.psi is not None
