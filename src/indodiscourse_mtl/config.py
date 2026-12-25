"""Single-source configuration loader and run-matrix definitions."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

TASKS: tuple[str, str] = ("toxicity", "polarization")


@dataclass(frozen=True)
class ConditionSpec:
    """Specification for one of the five experimental training conditions."""

    name: str
    kind: str  # "stl" or "mtl"
    tasks: tuple[str, ...]
    lambda_tox: float | None = None

    @property
    def lambda_pol(self) -> float | None:
        if self.lambda_tox is None:
            return None
        return round(1.0 - self.lambda_tox, 10)


@dataclass(frozen=True)
class RunSpec:
    """One (condition, fold, seed) training session in the 75-run matrix."""

    condition: ConditionSpec
    fold: int
    seed: int

    @property
    def run_id(self) -> str:
        return f"{self.condition.name}_fold{self.fold}_seed{self.seed}"


@dataclass(frozen=True)
class ExperimentConfig:
    """Parsed representation of ``config/experiment.toml``."""

    raw: dict[str, Any]
    source_path: Path | None

    @property
    def experiment(self) -> dict[str, Any]:
        return self.raw["experiment"]

    @property
    def dataset(self) -> dict[str, Any]:
        return self.raw["dataset"]

    @property
    def schema(self) -> dict[str, str]:
        return self.raw["dataset"]["schema"]

    @property
    def sample(self) -> dict[str, Any]:
        return self.raw["dataset"]["sample"]

    @property
    def model(self) -> dict[str, Any]:
        return self.raw["model"]

    @property
    def split(self) -> dict[str, Any]:
        return self.raw["split"]

    @property
    def training(self) -> dict[str, Any]:
        return self.raw["training"]

    @property
    def optimizer(self) -> dict[str, Any]:
        return self.raw["training"]["optimizer"]

    @property
    def evaluation(self) -> dict[str, Any]:
        return self.raw["evaluation"]

    @property
    def smoke_test(self) -> dict[str, Any]:
        return self.raw["smoke_test"]

    @property
    def kaggle(self) -> dict[str, Any]:
        return self.raw["kaggle"]

    def get_condition(self, name: str) -> ConditionSpec:
        for spec in get_condition_specs(self):
            if spec.name == name:
                return spec
        raise KeyError(f"Unknown condition: {name!r}")


def _find_default_config_path() -> Path:
    """Locate ``config/experiment.toml`` from package or working directory."""
    candidates = [
        Path.cwd() / "config" / "experiment.toml",
        Path(__file__).resolve().parents[2] / "config" / "experiment.toml",
    ]
    for path in candidates:
        if path.is_file():
            return path
    searched = ", ".join(str(p) for p in candidates)
    raise FileNotFoundError(f"Could not locate experiment.toml. Searched: {searched}")


def load_config(path: str | Path | None = None) -> ExperimentConfig:
    """Load and lightly validate ``config/experiment.toml``."""
    cfg_path = Path(path) if path is not None else _find_default_config_path()
    with cfg_path.open("rb") as stream:
        raw = tomllib.load(stream)
    cfg = ExperimentConfig(raw=raw, source_path=cfg_path.resolve())
    _validate_config(cfg)
    return cfg


def _validate_config(cfg: ExperimentConfig) -> None:
    required_sections = ("experiment", "dataset", "model", "split", "training", "evaluation")
    for section in required_sections:
        if section not in cfg.raw:
            raise ValueError(f"Missing required TOML section: [{section}]")

    conditions = get_condition_specs(cfg)
    expected_names = list(cfg.training["conditions"])
    if [c.name for c in conditions] != expected_names:
        raise ValueError("Condition specs do not match [training].conditions")

    expected_runs = len(conditions) * int(cfg.split["folds"]) * len(cfg.training["seeds"])
    if int(cfg.experiment["planned_training_runs"]) != expected_runs:
        raise ValueError(
            f"planned_training_runs ({cfg.experiment['planned_training_runs']}) "
            f"does not match grid size ({expected_runs})"
        )


def get_condition_specs(cfg: ExperimentConfig) -> list[ConditionSpec]:
    """Return the five ordered experimental conditions matching Chapter III."""
    specs: list[ConditionSpec] = []
    for name in cfg.training["conditions"]:
        if name == "stl_toxicity":
            specs.append(ConditionSpec(name=name, kind="stl", tasks=("toxicity",)))
        elif name == "stl_polarization":
            specs.append(ConditionSpec(name=name, kind="stl", tasks=("polarization",)))
        elif name == "mtl_lambda_03":
            specs.append(ConditionSpec(name=name, kind="mtl", tasks=TASKS, lambda_tox=0.3))
        elif name == "mtl_lambda_05":
            specs.append(ConditionSpec(name=name, kind="mtl", tasks=TASKS, lambda_tox=0.5))
        elif name == "mtl_lambda_07":
            specs.append(ConditionSpec(name=name, kind="mtl", tasks=TASKS, lambda_tox=0.7))
        else:
            raise ValueError(f"Unsupported condition name in config: {name!r}")
    return specs


def build_run_matrix(
    cfg: ExperimentConfig,
    *,
    fold: int | None = None,
    conditions: list[str] | tuple[str, ...] | None = None,
    seeds: list[int] | tuple[int, ...] | None = None,
) -> list[RunSpec]:
    """Return the deterministic list of runs, optionally filtered by fold/condition/seed."""
    all_conditions = get_condition_specs(cfg)
    cond_filter = set(conditions) if conditions is not None else None
    seed_filter = set(int(s) for s in seeds) if seeds is not None else None

    if fold is not None:
        max_folds = int(cfg.split["folds"])
        if not (1 <= fold <= max_folds):
            raise ValueError(f"fold must be in 1..{max_folds}, got {fold}")
        folds = [int(fold)]
    else:
        folds = list(range(1, int(cfg.split["folds"]) + 1))

    runs: list[RunSpec] = []
    for k in folds:
        for cond in all_conditions:
            if cond_filter is not None and cond.name not in cond_filter:
                continue
            for seed in cfg.training["seeds"]:
                seed_int = int(seed)
                if seed_filter is not None and seed_int not in seed_filter:
                    continue
                runs.append(RunSpec(condition=cond, fold=k, seed=seed_int))
    return runs
