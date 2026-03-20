# MLOps Model Registry & Deployment Pipeline

Production model lifecycle management for LLM and ML deployments. Handles versioning, A/B deployment, canary rollouts, monitoring, drift detection, and automated rollback.

The gap between "model works in notebook" and "model works in production at 3 AM on a Sunday" is where this lives.

## Lifecycle

```
Train → Register → Evaluate → Stage → Canary (10%) → Promote (50%) → Full → Monitor
                                                                          │
                                          Drift Detected ─────────────────┘
                                               │
                                               ▼
                                          Auto-Rollback → Alert → Retrain
```

## Features

- **Model Registry**: Version, tag, and track every model artifact with metadata (training config, eval scores, data snapshot)
- **Canary Deployments**: Route 10% traffic to new model, compare metrics against incumbent before full promotion
- **A/B Traffic Splitting**: Configurable traffic allocation with statistical significance testing
- **Drift Detection**: Statistical tests (PSI, KS, JS divergence) on input distributions and output quality metrics
- **Auto-Rollback**: If quality metrics drop below threshold during canary, automatically revert to previous version
- **Deployment Hooks**: Pre-deploy eval gate (must pass evaluation suite), post-deploy monitoring auto-start

## Project Structure

```
mlops-model-registry/
├── README.md
├── requirements.txt
├── registry/
│   ├── __init__.py
│   ├── model_registry.py     # Version management, tagging, metadata
│   ├── artifact_store.py     # Model artifact storage (S3/GCS)
│   └── lineage.py            # Data + training lineage tracking
├── deployment/
│   ├── __init__.py
│   ├── deployer.py           # Canary, blue/green, A/B deployment
│   ├── traffic_router.py     # Traffic splitting with sticky sessions
│   ├── rollback.py           # Automated rollback engine
│   └── hooks.py              # Pre/post deployment hooks
├── monitoring/
│   ├── __init__.py
│   ├── quality_monitor.py    # Real-time quality metric tracking
│   ├── drift_detector.py     # Input/output distribution drift
│   ├── latency_tracker.py    # P50/P95/P99 latency monitoring
│   └── alerting.py           # Threshold-based alerting
├── tests/
│   ├── test_registry.py
│   ├── test_deployment.py
│   ├── test_drift.py
│   └── test_rollback.py
└── examples/
    ├── deploy_new_model.py
    └── monitor_production.py
```

## Quick Start

```python
from registry import ModelRegistry
from deployment import CanaryDeployer
from monitoring import QualityMonitor, DriftDetector

# Register a new model version
registry = ModelRegistry(store="s3://models")
version = registry.register(
    model_name="advisor-tone",
    artifact_path="checkpoints/tone-v3/",
    metadata={
        "base_model": "mistral-7b",
        "method": "lora",
        "eval_score": 0.87,
        "training_data": "data/tone_v3_20240315",
    },
)

# Deploy as canary (10% traffic)
deployer = CanaryDeployer(registry=registry)
deployment = deployer.deploy_canary(
    model_name="advisor-tone",
    new_version=version.id,
    traffic_pct=10,
    auto_promote_after_hours=24,
    rollback_on={"tone_score": ("below", 0.85), "latency_p95": ("above", 500)},
)

# Monitor
monitor = QualityMonitor(deployment_id=deployment.id)
monitor.start(
    metrics=["tone_score", "grounding_score", "latency_p95"],
    check_interval_seconds=300,
    alert_channel="slack:#ml-alerts",
)

drift = DriftDetector(deployment_id=deployment.id)
drift.start(
    reference_window_hours=168,  # Last 7 days as baseline
    test_window_hours=24,
    methods=["psi", "ks_test"],
    drift_threshold=0.1,
)
```

