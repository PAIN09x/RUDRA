"""Validated configuration dataclasses for the Phase 01 RUDRA training engine."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from indian_ai_lab.hardware.memory_budget import ResourceBudget
from indian_ai_lab.utils.validation import load_json_config, validate_positive_int


@dataclass(frozen=True)
class ModelSpec:
    """Model architecture configuration using neutral model identifiers."""

    model_type: str = "experimental_mlp"
    input_dim: int = 32
    hidden_dims: tuple[int, ...] = (128, 128)
    num_classes: int = 4
    activation: str = "GELU"
    dropout: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_type": self.model_type,
            "input_dim": int(self.input_dim),
            "hidden_dims": [int(w) for w in self.hidden_dims],
            "num_classes": int(self.num_classes),
            "activation": self.activation,
            "dropout": float(self.dropout),
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> ModelSpec:
        model_type = str(raw.get("model_type", "experimental_mlp"))
        if model_type not in {"experimental_mlp", "SmokeMLP"}:
            raise ValueError(f"Unsupported model_type: {model_type!r}")
        hidden = tuple(validate_positive_int(int(w), "hidden_dims[]") for w in raw["hidden_dims"])
        if not hidden:
            raise ValueError("hidden_dims must not be empty.")
        dropout = float(raw.get("dropout", 0.0))
        if dropout < 0.0 or dropout >= 1.0:
            raise ValueError(f"dropout must be in [0.0, 1.0), got {dropout}")
        return cls(
            model_type=model_type,
            input_dim=validate_positive_int(int(raw["input_dim"]), "input_dim"),
            hidden_dims=hidden,
            num_classes=validate_positive_int(int(raw["num_classes"]), "num_classes"),
            activation=str(raw.get("activation", "GELU")),
            dropout=dropout,
        )


@dataclass(frozen=True)
class DataSpec:
    """Dataset generation configuration."""

    dataset_name: str = "synthetic_multiring_v2"
    seed: int = 42
    num_classes: int = 4
    input_dim: int = 32
    train_samples: int = 1024
    val_samples: int = 256
    test_samples: int = 256
    noise_std: float = 0.22

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> DataSpec:
        noise = float(raw.get("noise_std", 0.22))
        if noise < 0.0:
            raise ValueError(f"noise_std must be >= 0, got {noise}")
        return cls(
            dataset_name=str(raw["dataset_name"]),
            seed=int(raw["seed"]),
            num_classes=validate_positive_int(int(raw["num_classes"]), "num_classes"),
            input_dim=validate_positive_int(int(raw["input_dim"]), "input_dim"),
            train_samples=validate_positive_int(int(raw["train_samples"]), "train_samples"),
            val_samples=validate_positive_int(int(raw["val_samples"]), "val_samples"),
            test_samples=validate_positive_int(int(raw["test_samples"]), "test_samples"),
            noise_std=noise,
        )


@dataclass(frozen=True)
class TrainingSpec:
    """Optimizer, scheduler, accumulation, and execution budget parameters."""

    seed: int = 101
    device: str = "auto"
    precision: str = "float32"
    deterministic: bool = True
    optimizer: str = "AdamW"
    learning_rate: float = 0.004
    weight_decay: float = 0.0001
    betas: tuple[float, float] = (0.9, 0.999)
    scheduler: str = "cosine"
    warmup_steps: int = 8
    min_lr_ratio: float = 0.1
    max_grad_norm: float = 1.0
    micro_batch_size: int = 32
    gradient_accumulation_steps: int = 2
    max_epochs: int = 10
    max_steps: int = 160
    eval_every_steps: int = 20
    checkpoint_every_steps: int = 40
    max_oom_retries: int = 2

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["betas"] = [float(self.betas[0]), float(self.betas[1])]
        return d

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> TrainingSpec:
        lr = float(raw["learning_rate"])
        if lr <= 0.0:
            raise ValueError(f"learning_rate must be > 0, got {lr}")
        betas_raw = raw.get("betas", [0.9, 0.999])
        if len(betas_raw) != 2:
            raise ValueError("betas must contain exactly 2 floats.")
        betas = (float(betas_raw[0]), float(betas_raw[1]))
        if not (0.0 <= betas[0] < 1.0 and 0.0 <= betas[1] < 1.0):
            raise ValueError(f"Invalid AdamW betas: {betas}")
        sched = str(raw.get("scheduler", "cosine")).lower()
        if sched not in {"cosine", "constant"}:
            raise ValueError(f"Unsupported scheduler {sched!r}; expected 'cosine' or 'constant'.")
        max_grad_norm = float(raw.get("max_grad_norm", 1.0))
        if max_grad_norm < 0.0:
            raise ValueError("max_grad_norm must be >= 0.")
        warmup = int(raw.get("warmup_steps", 0))
        if warmup < 0:
            raise ValueError("warmup_steps must be >= 0.")
        return cls(
            seed=int(raw.get("seed", 101)),
            device=str(raw.get("device", "auto")),
            precision=str(raw.get("precision", "float32")),
            deterministic=bool(raw.get("deterministic", True)),
            optimizer=str(raw.get("optimizer", "AdamW")),
            learning_rate=lr,
            weight_decay=float(raw.get("weight_decay", 0.0)),
            betas=betas,
            scheduler=sched,
            warmup_steps=warmup,
            min_lr_ratio=float(raw.get("min_lr_ratio", 0.1)),
            max_grad_norm=max_grad_norm,
            micro_batch_size=validate_positive_int(int(raw["micro_batch_size"]), "micro_batch_size"),
            gradient_accumulation_steps=validate_positive_int(
                int(raw["gradient_accumulation_steps"]), "gradient_accumulation_steps"
            ),
            max_epochs=validate_positive_int(int(raw["max_epochs"]), "max_epochs"),
            max_steps=validate_positive_int(int(raw["max_steps"]), "max_steps"),
            eval_every_steps=validate_positive_int(int(raw["eval_every_steps"]), "eval_every_steps"),
            checkpoint_every_steps=validate_positive_int(
                int(raw["checkpoint_every_steps"]), "checkpoint_every_steps"
            ),
            max_oom_retries=max(0, int(raw.get("max_oom_retries", 2))),
        )


@dataclass(frozen=True)
class Phase01Config:
    """Complete validated configuration for a Phase 01 training run."""

    schema_version: str = "1.0.0"
    experiment_name: str = "phase01_local_engine_baseline"
    model: ModelSpec = field(default_factory=ModelSpec)
    data: DataSpec = field(default_factory=DataSpec)
    training: TrainingSpec = field(default_factory=TrainingSpec)
    resources: ResourceBudget = field(default_factory=ResourceBudget)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "experiment_name": self.experiment_name,
            "model": self.model.to_dict(),
            "data": self.data.to_dict(),
            "training": self.training.to_dict(),
            "resources": asdict(self.resources),
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> Phase01Config:
        model = ModelSpec.from_dict(raw["model"])
        data = DataSpec.from_dict(raw["data"])
        if model.input_dim != data.input_dim:
            raise ValueError(
                f"model.input_dim ({model.input_dim}) != data.input_dim ({data.input_dim})"
            )
        if model.num_classes != data.num_classes:
            raise ValueError(
                f"model.num_classes ({model.num_classes}) != data.num_classes ({data.num_classes})"
            )
        training = TrainingSpec.from_dict(raw["training"])
        resources = ResourceBudget.from_dict(raw.get("resources", {}))
        return cls(
            schema_version=str(raw.get("schema_version", "1.0.0")),
            experiment_name=str(raw.get("experiment_name", "phase01_run")),
            model=model,
            data=data,
            training=training,
            resources=resources,
        )

    @classmethod
    def from_json_file(cls, path: Path) -> Phase01Config:
        return cls.from_dict(load_json_config(path))
