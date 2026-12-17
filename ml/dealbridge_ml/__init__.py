"""Offline DealBridge ML pipeline foundation.

This package is a build-time / offline Python component only. It is not
imported by the Forge app, not included in the Forge bundle, and does not
change the Phase 1 rule-based risk engine.
"""

from .schema import (
    CATEGORY_VALUES,
    DATASET_SCHEMA_VERSION,
    FEATURE_NAMES,
    PHASE1_LEVEL_VALUES,
    SchemaValidationError,
    validate_features,
    validate_record,
)

__all__ = [
    "CATEGORY_VALUES",
    "DATASET_SCHEMA_VERSION",
    "FEATURE_NAMES",
    "PHASE1_LEVEL_VALUES",
    "SchemaValidationError",
    "validate_features",
    "validate_record",
]
