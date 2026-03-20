"""MLOps Model Registry — Demo

Shows model registration, canary deployment, and drift detection.
"""

import logging
import random
from registry.model_registry import ModelRegistry, ModelStage
from deployment.canary import CanaryDeployer, CanaryConfig
from monitoring.drift import DriftDetector

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-5s %(name)s: %(message)s", datefmt="%H:%M:%S")


def main():
    print(f"\n{'='*60}")
    print("  MLOps Model Registry — Demo")
    print(f"{'='*60}")

    # 1. Registry
    print(f"\n--- Model Registry ---")
    reg = ModelRegistry()

    v1 = reg.register("advisor-tone", "s3://models/tone-v1/",
                       metadata={"base": "mistral-7b", "method": "lora"},
                       eval_scores={"tone": 0.82, "accuracy": 0.78},
                       tags=["baseline"])
    v2 = reg.register("advisor-tone", "s3://models/tone-v2/",
                       metadata={"base": "mistral-7b", "method": "lora", "data": "expanded"},
                       eval_scores={"tone": 0.89, "accuracy": 0.84},
                       tags=["improved"])
    v3 = reg.register("advisor-tone", "s3://models/tone-v3/",
                       eval_scores={"tone": 0.91, "accuracy": 0.86})

    print(f"  Registered: {[v.id for v in reg.list_versions('advisor-tone')]}")

    # Promote v1 to production
    reg.promote("advisor-tone", 1, ModelStage.STAGED)
    reg.promote("advisor-tone", 1, ModelStage.CANARY)
    reg.promote("advisor-tone", 1, ModelStage.PRODUCTION)
    print(f"  Production: {reg.get_production('advisor-tone').id}")

    # 2. Canary deployment
    print(f"\n--- Canary Deployment ---")
    canary = CanaryDeployer(CanaryConfig(initial_traffic_pct=20, promote_after_requests=50))
    canary.start_canary("advisor-tone", control_version=1, canary_version=2)

    # Simulate traffic
    for i in range(60):
        version = canary.route_request("advisor-tone")
        score = 0.85 + random.gauss(0, 0.04) if version == 2 else 0.80 + random.gauss(0, 0.05)
        canary.record_metric("advisor-tone", version, score)

    comp = canary.get_comparison("advisor-tone")
    print(f"  Control (v{comp['control']['version']}): {comp['control']['avg_score']:.3f} ({comp['control']['n']} reqs)")
    print(f"  Canary  (v{comp['canary']['version']}): {comp['canary']['avg_score']:.3f} ({comp['canary']['n']} reqs)")
    print(f"  Lift: {comp['lift_pct']:.1f}% | Status: {comp['status']}")

    # 3. Drift detection
    print(f"\n--- Drift Detection ---")
    drift = DriftDetector(baseline_window=200, recent_window=50, threshold=0.05)

    # Simulate stable period
    for _ in range(200):
        drift.record("tone_score", 0.88 + random.gauss(0, 0.03))

    # Simulate degradation
    for _ in range(50):
        drift.record("tone_score", 0.75 + random.gauss(0, 0.04))

    alert = drift.check("tone_score")
    print(f"  Metric: {alert.metric}")
    print(f"  Baseline: {alert.baseline_mean:.3f} → Current: {alert.current_mean:.3f}")
    print(f"  Drift: {alert.drift_magnitude:.3f} | PSI: {alert.psi}")
    print(f"  Action: {alert.action}")

    # 4. Rollback
    print(f"\n--- Rollback ---")
    reg.promote("advisor-tone", 2, ModelStage.STAGED)
    reg.promote("advisor-tone", 2, ModelStage.CANARY)
    reg.promote("advisor-tone", 2, ModelStage.PRODUCTION)
    print(f"  Production after promote v2: {reg.get_production('advisor-tone').id}")

    rolled = reg.rollback("advisor-tone")
    print(f"  After rollback: {reg.get_production('advisor-tone').id}")

    print(f"\n  Registry stats: {reg.stats}")
    print(f"\n  Event history:")
    for e in reg.get_history("advisor-tone")[-5:]:
        print(f"    {e.action}: {e.model_id} {e.from_stage or ''} → {e.to_stage or ''}")

    print(f"\n{'='*60}")
    print("  Demo complete.")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
