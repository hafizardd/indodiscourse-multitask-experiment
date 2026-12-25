"""IndoDiscourse Multi-Task Learning experiment package."""

from indodiscourse_mtl.config import (
    ConditionSpec,
    ExperimentConfig,
    RunSpec,
    build_run_matrix,
    get_condition_specs,
    load_config,
)

__version__ = "0.2.0"

__all__ = [
    "ConditionSpec",
    "ExperimentConfig",
    "RunSpec",
    "__version__",
    "build_run_matrix",
    "get_condition_specs",
    "load_config",
]
