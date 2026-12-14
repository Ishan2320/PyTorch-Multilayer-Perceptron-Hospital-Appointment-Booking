import argparse
import json
import sys
import torch

from src.config import ConfigError, load_settings
from src.mlp_model import (
    DigitMLP,
    ValidationError,
    generate_digit_samples,
    predict_digits,
    train_mlp,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train and run a lightweight PyTorch MLP digit classifier for hospital booking."
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=8,
        help="Number of sample digit images to run inference on (1..64).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    try:
        settings = load_settings()
        args = parse_args(argv)
        torch.manual_seed(settings.seed)

        train_x, train_y = generate_digit_samples(num_samples=120, seed=settings.seed)
        model = DigitMLP(input_dim=784, hidden_dim=settings.hidden_dim, num_classes=10)
        train_res = train_mlp(
            model=model,
            images=train_x,
            labels=train_y,
            epochs=settings.epochs,
            max_batch_size=settings.max_batch_size,
        )

        test_x, _ = generate_digit_samples(num_samples=args.samples, seed=settings.seed + 1)
        pred_res = predict_digits(
            model=model,
            images=test_x,
            max_batch_size=settings.max_batch_size,
        )

        print(json.dumps({
            "env": settings.app_env,
            "hidden_dim": settings.hidden_dim,
            "epochs": train_res.epochs_run,
            "final_loss": round(train_res.final_loss, 4),
            "train_time_ms": round(train_res.train_time_ms, 3),
            "predict_time_ms": round(pred_res.predict_time_ms, 3),
            "predictions": pred_res.predictions,
        }))
        return 0
    except (ConfigError, ValidationError) as exc:
        print(json.dumps({"error": str(exc)}), file=sys.stderr)
        return 1
    except Exception:
        print(json.dumps({"error": "Unexpected internal error."}), file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
