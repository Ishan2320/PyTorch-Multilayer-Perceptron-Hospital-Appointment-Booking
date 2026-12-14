import os
from dataclasses import dataclass


class ConfigError(ValueError):
    """Raised when environment configuration is invalid."""


@dataclass(frozen=True)
class Settings:
    app_env: str
    hidden_dim: int
    epochs: int
    max_batch_size: int
    seed: int


def _parse_int_env(name: str, default: int, min_val: int, max_val: int) -> int:
    raw = os.getenv(name, str(default)).strip()
    try:
        value = int(raw)
    except ValueError as exc:
        raise ConfigError(f"{name} must be an integer.") from exc
    if not min_val <= value <= max_val:
        raise ConfigError(f"{name} must be between {min_val} and {max_val}.")
    return value


def load_settings() -> Settings:
    app_env = os.getenv("APP_ENV", "production").strip().lower()
    if app_env not in {"development", "staging", "production", "test"}:
        raise ConfigError("APP_ENV must be development, staging, production, or test.")

    return Settings(
        app_env=app_env,
        hidden_dim=_parse_int_env("MLP_HIDDEN_DIM", 128, 16, 1024),
        epochs=_parse_int_env("MLP_EPOCHS", 3, 1, 50),
        max_batch_size=_parse_int_env("MAX_BATCH_SIZE", 64, 1, 512),
        seed=_parse_int_env("SEED", 42, 0, 2**31 - 1),
    )
