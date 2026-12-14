import math
import pytest
import torch

from src.config import ConfigError, load_settings
from src.mlp_model import (
    DigitMLP,
    ValidationError,
    generate_digit_samples,
    predict_digits,
    train_mlp,
    validate_image_batch,
)


def test_train_and_predict_valid_batch():
    x, y = generate_digit_samples(num_samples=60, seed=42)
    model = DigitMLP(input_dim=784, hidden_dim=64, num_classes=10)

    train_res = train_mlp(model, x, y, epochs=2, max_batch_size=64)
    assert math.isfinite(train_res.final_loss)
    assert train_res.train_time_ms >= 0

    pred_res = predict_digits(model, x[:5], max_batch_size=64)
    assert len(pred_res.predictions) == 5
    assert all(0 <= digit <= 9 for digit in pred_res.predictions)
    assert pred_res.predict_time_ms >= 0


def test_edge_cases_and_invalid_inputs():
    with pytest.raises(ValidationError):
        validate_image_batch("not-a-tensor")

    with pytest.raises(ValidationError):
        validate_image_batch(torch.zeros((2, 16, 16)))

    with pytest.raises(ValidationError):
        validate_image_batch(torch.zeros((0, 28, 28)))

    with pytest.raises(ValidationError):
        validate_image_batch(torch.zeros((10, 28, 28)), max_batch_size=5)

    nan_batch = torch.zeros((2, 28, 28))
    nan_batch[0, 0, 0] = float("nan")
    with pytest.raises(ValidationError):
        validate_image_batch(nan_batch)


def test_invalid_environment_setting(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("MLP_HIDDEN_DIM", "0")
    with pytest.raises(ConfigError):
        load_settings()
