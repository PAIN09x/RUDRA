"""Small scratch-initialized MLP and deterministic synthetic classification dataset."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn


@dataclass(frozen=True)
class SyntheticDatasetSplits:
    """Strictly disjoint deterministic train, validation, and test tensor splits."""

    x_train: torch.Tensor
    y_train: torch.Tensor
    x_val: torch.Tensor
    y_val: torch.Tensor
    x_test: torch.Tensor
    y_test: torch.Tensor
    seed: int
    dataset_name: str


class SmokeMLP(nn.Module):
    """Lightweight randomly initialized MLP for Phase 00 training verification."""

    def __init__(
        self,
        input_dim: int = 16,
        hidden_dims: list[int] | None = None,
        num_classes: int = 4,
        activation: str = "GELU",
    ) -> None:
        super().__init__()
        if hidden_dims is None:
            hidden_dims = [64, 64]
        if not hidden_dims:
            raise ValueError("hidden_dims must contain at least one hidden layer width.")

        act_name = activation.upper()
        if act_name == "GELU":
            act_factory: type[nn.Module] = nn.GELU
        elif act_name == "RELU":
            act_factory = nn.ReLU
        else:
            raise ValueError(f"Unsupported activation {activation!r}; expected 'GELU' or 'RELU'.")

        layers: list[nn.Module] = []
        in_features = input_dim
        for width in hidden_dims:
            layers.append(nn.Linear(in_features, width))
            layers.append(act_factory())
            in_features = width
        layers.append(nn.Linear(in_features, num_classes))

        self.net = nn.Sequential(*layers)
        self.model_config: dict[str, Any] = {
            "architecture": "SmokeMLP",
            "input_dim": int(input_dim),
            "hidden_dims": [int(w) for w in hidden_dims],
            "num_classes": int(num_classes),
            "activation": activation,
        }
        self._init_random_weights()

    def _init_random_weights(self) -> None:
        """Initialize weights from scratch using standard Kaiming/Xavier schemes."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.kaiming_normal_(module.weight, nonlinearity="relu")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def _sample_split(
    generator: torch.Generator,
    centers: torch.Tensor,
    num_samples: int,
    noise_std: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    num_classes, input_dim = centers.shape
    labels = torch.arange(num_samples, dtype=torch.long) % num_classes
    perm = torch.randperm(num_samples, generator=generator)
    labels = labels[perm]
    noise = torch.randn((num_samples, input_dim), generator=generator, dtype=torch.float32) * noise_std
    features = centers[labels] + noise
    return features, labels


def generate_synthetic_splits(
    seed: int = 42,
    num_classes: int = 4,
    input_dim: int = 16,
    train_samples: int = 1024,
    val_samples: int = 256,
    test_samples: int = 256,
    noise_std: float = 0.18,
    dataset_name: str = "deterministic_2d_ring_clusters_v1",
) -> SyntheticDatasetSplits:
    """Generate deterministic, non-overlapping synthetic classification splits.

    Each class sits at a distinct radial/orthogonal prototype in R^input_dim with
    controlled Gaussian noise so an MLP reliably learns from random initialization.
    """
    if num_classes < 2 or input_dim < 2:
        raise ValueError("num_classes and input_dim must both be >= 2.")

    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    angles = torch.linspace(0.0, 2.0 * torch.pi, steps=num_classes + 1)[:-1]
    centers = torch.zeros((num_classes, input_dim), dtype=torch.float32)
    centers[:, 0] = 1.6 * torch.cos(angles)
    centers[:, 1] = 1.6 * torch.sin(angles)
    if input_dim >= num_classes:
        for idx in range(num_classes):
            centers[idx, idx] += 0.9

    x_train, y_train = _sample_split(gen, centers, train_samples, noise_std)
    x_val, y_val = _sample_split(gen, centers, val_samples, noise_std)
    x_test, y_test = _sample_split(gen, centers, test_samples, noise_std)

    return SyntheticDatasetSplits(
        x_train=x_train,
        y_train=y_train,
        x_val=x_val,
        y_val=y_val,
        x_test=x_test,
        y_test=y_test,
        seed=int(seed),
        dataset_name=dataset_name,
    )
