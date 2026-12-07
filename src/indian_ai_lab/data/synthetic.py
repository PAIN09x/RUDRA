"""Reproducible synthetic classification datasets with explicit fingerprints."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any

import torch

DATASET_SCHEMA_VERSION = "2.0.0"


@dataclass(frozen=True)
class DatasetBundle:
    """Strictly separated train, validation, and test splits with deterministic fingerprint."""

    x_train: torch.Tensor
    y_train: torch.Tensor
    x_val: torch.Tensor
    y_val: torch.Tensor
    x_test: torch.Tensor
    y_test: torch.Tensor
    seed: int
    dataset_name: str
    fingerprint: str

    def metadata(self) -> dict[str, Any]:
        return {
            "dataset_name": self.dataset_name,
            "seed": self.seed,
            "fingerprint": self.fingerprint,
            "train_samples": int(self.x_train.shape[0]),
            "val_samples": int(self.x_val.shape[0]),
            "test_samples": int(self.x_test.shape[0]),
            "input_dim": int(self.x_train.shape[1]),
        }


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


def compute_dataset_fingerprint(
    dataset_name: str,
    seed: int,
    num_classes: int,
    input_dim: int,
    train_samples: int,
    val_samples: int,
    test_samples: int,
    noise_std: float,
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    x_val: torch.Tensor,
    y_val: torch.Tensor,
    x_test: torch.Tensor,
    y_test: torch.Tensor,
) -> str:
    """Hash the spec and every split's ordered CPU tensor bytes in bounded chunks."""
    spec = {
        "schema_version": DATASET_SCHEMA_VERSION,
        "dataset_name": dataset_name,
        "seed": int(seed),
        "num_classes": int(num_classes),
        "input_dim": int(input_dim),
        "train_samples": int(train_samples),
        "val_samples": int(val_samples),
        "test_samples": int(test_samples),
        "noise_std": float(noise_std),
    }
    hasher = hashlib.sha256()
    hasher.update(json.dumps(spec, sort_keys=True).encode("utf-8"))
    for split, features, targets in (
        ("train", x_train, y_train), ("validation", x_val, y_val), ("test", x_test, y_test)
    ):
        for field, tensor in (("features", features), ("targets", targets)):
            array = tensor.detach().cpu().numpy()
            dtype = array.dtype.newbyteorder("<")
            header = (split, field, tuple(array.shape), dtype.str)
            hasher.update(json.dumps(header, separators=(",", ":")).encode("ascii") + b"\n")
            for start in range(0, len(array), 256):
                chunk = array[start : start + 256].astype(dtype, order="C", copy=False)
                hasher.update(memoryview(chunk).cast("B"))
    return hasher.hexdigest()


def build_synthetic_dataset(
    dataset_name: str = "synthetic_multiring_v2",
    seed: int = 42,
    num_classes: int = 4,
    input_dim: int = 32,
    train_samples: int = 1024,
    val_samples: int = 256,
    test_samples: int = 256,
    noise_std: float = 0.22,
) -> DatasetBundle:
    """Create deterministic, strictly disjoint train/val/test synthetic splits."""
    if num_classes < 2 or input_dim < 2:
        raise ValueError("num_classes and input_dim must be >= 2.")
    if min(train_samples, val_samples, test_samples) <= 0:
        raise ValueError("Split sizes must be positive integers.")

    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    angles = torch.linspace(0.0, 2.0 * torch.pi, steps=num_classes + 1)[:-1]
    centers = torch.zeros((num_classes, input_dim), dtype=torch.float32)
    centers[:, 0] = 1.6 * torch.cos(angles)
    centers[:, 1] = 1.6 * torch.sin(angles)
    for cls_idx in range(num_classes):
        col = (cls_idx * 2) % input_dim
        centers[cls_idx, col] += 0.9

    x_train, y_train = _sample_split(gen, centers, train_samples, noise_std)
    x_val, y_val = _sample_split(gen, centers, val_samples, noise_std)
    x_test, y_test = _sample_split(gen, centers, test_samples, noise_std)

    fp = compute_dataset_fingerprint(
        dataset_name=dataset_name,
        seed=seed,
        num_classes=num_classes,
        input_dim=input_dim,
        train_samples=train_samples,
        val_samples=val_samples,
        test_samples=test_samples,
        noise_std=noise_std,
        x_train=x_train,
        y_train=y_train,
        x_val=x_val,
        y_val=y_val,
        x_test=x_test,
        y_test=y_test,
    )
    return DatasetBundle(
        x_train=x_train,
        y_train=y_train,
        x_val=x_val,
        y_val=y_val,
        x_test=x_test,
        y_test=y_test,
        seed=int(seed),
        dataset_name=dataset_name,
        fingerprint=fp,
    )
