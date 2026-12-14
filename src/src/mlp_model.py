from dataclasses import dataclass
import time
import torch
import torch.nn as nn


class ValidationError(ValueError):
    """Raised when tensor inputs or hyperparameters fail validation."""


@dataclass
class TrainResult:
    epochs_run: int
    final_loss: float
    train_time_ms: float


@dataclass
class PredictResult:
    predictions: list[int]
    predict_time_ms: float


class DigitMLP(nn.Module):
    """Lightweight Multilayer Perceptron for 28x28 flattened digit inputs."""

    def __init__(self, input_dim: int = 784, hidden_dim: int = 128, num_classes: int = 10) -> None:
        super().__init__()
        if input_dim <= 0 or hidden_dim <= 0 or num_classes <= 1:
            raise ValidationError("Model dimensions must be positive integers.")
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def validate_image_batch(images: object, max_batch_size: int = 64) -> torch.Tensor:
    if not isinstance(images, torch.Tensor):
        raise ValidationError("Input batch must be a torch.Tensor.")
    if images.ndim != 3 or images.shape[1:] != (28, 28):
        raise ValidationError("Expected tensor shape (batch_size, 28, 28).")
    if images.shape[0] == 0 or images.shape[0] > max_batch_size:
        raise ValidationError(f"Batch size must be between 1 and {max_batch_size}.")
    if not torch.isfinite(images).all():
        raise ValidationError("Input tensor contains NaN or Inf values.")
    return images.float()


def generate_digit_samples(num_samples: int = 200, seed: int = 42) -> tuple[torch.Tensor, torch.Tensor]:
    """Generates structured 28x28 digit-like patterns (0-9) for fast, offline-safe training and tests."""
    if num_samples < 10 or num_samples > 5000:
        raise ValidationError("num_samples must be between 10 and 5000.")

    generator = torch.Generator().manual_seed(seed)
    x = torch.zeros((num_samples, 28, 28), dtype=torch.float32)
    y = torch.arange(num_samples, dtype=torch.long) % 10

    for idx in range(num_samples):
        digit = int(y[idx].item())
        row_start = 4 + (digit % 4) * 4
        col_start = 4 + (digit % 5) * 3
        x[idx, row_start : row_start + 8, col_start : col_start + 8] = 0.85

    noise = torch.randn((num_samples, 28, 28), generator=generator) * 0.05
    x = torch.clamp(x + noise, 0.0, 1.0)
    return x, y


def train_mlp(
    model: DigitMLP,
    images: torch.Tensor,
    labels: torch.Tensor,
    epochs: int = 3,
    lr: float = 1e-2,
    max_batch_size: int = 64,
) -> TrainResult:
    valid_x = validate_image_batch(images, max_batch_size=max_batch_size)
    if not isinstance(labels, torch.Tensor) or labels.ndim != 1 or labels.shape[0] != valid_x.shape[0]:
        raise ValidationError("Labels must be a 1D tensor matching batch size.")
    if epochs < 1 or epochs > 50:
        raise ValidationError("epochs must be between 1 and 50.")

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    model.train()
    start = time.perf_counter()
    last_loss = 0.0

    for _ in range(epochs):
        optimizer.zero_grad()
        logits = model(valid_x)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()
        last_loss = float(loss.item())

    elapsed_ms = (time.perf_counter() - start) * 1000
    return TrainResult(epochs_run=epochs, final_loss=last_loss, train_time_ms=elapsed_ms)


def predict_digits(
    model: DigitMLP,
    images: torch.Tensor,
    max_batch_size: int = 64,
) -> PredictResult:
    valid_x = validate_image_batch(images, max_batch_size=max_batch_size)
    model.eval()
    start = time.perf_counter()
    with torch.no_grad():
        logits = model(valid_x)
        preds = torch.argmax(logits, dim=1).tolist()
    elapsed_ms = (time.perf_counter() - start) * 1000
    return PredictResult(predictions=[int(p) for p in preds], predict_time_ms=elapsed_ms)
