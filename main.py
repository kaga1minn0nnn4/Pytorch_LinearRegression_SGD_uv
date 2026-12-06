import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from torch import nn
from torch.utils.data import TensorDataset

from datasets import load_diabetes_dataset
from evaluation import evaluate_model
from models import MyLinear
from training import train_model


@dataclass(frozen=True)
class Config:
    seed: int = 2021
    epochs: int = 25
    batch_size: int = 64
    learning_rate: float = 0.01


def run(config: Config) -> dict[str, object]:
    torch.manual_seed(config.seed)
    x, x_test, y, y_test = load_diabetes_dataset(config.seed)
    dataset = TensorDataset(x, y)
    custom = MyLinear(x.shape[1], 1)
    builtin = nn.Linear(x.shape[1], 1)
    builtin.load_state_dict(custom.state_dict())
    history = {}
    scores = {}
    for name, model in [("MyLinear", custom), ("nn.Linear", builtin)]:
        history[name] = train_model(
            model,
            dataset,
            config.learning_rate,
            config.batch_size,
            config.epochs,
            config.seed,
        )
        scores[name] = evaluate_model(model, x_test, y_test)

    baseline = LinearRegression().fit(x.numpy(), y.numpy())
    scores["sklearn"] = float(
        mean_squared_error(y_test.numpy(), baseline.predict(x_test.numpy()))
    )
    return {
        "config": asdict(config),
        "train_size": len(x),
        "test_size": len(x_test),
        "test_mse": scores,
        "train_mse": history,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="3種類の線形回帰のテストMSEを比較")
    parser.add_argument("--seed", type=int, default=Config.seed)
    parser.add_argument("--epochs", type=int, default=Config.epochs)
    parser.add_argument("--batch-size", type=int, default=Config.batch_size)
    parser.add_argument("--learning-rate", type=float, default=Config.learning_rate)
    parser.add_argument("--output", type=Path, default=Path("results/metrics.json"))
    args = parser.parse_args()
    if (
        args.epochs < 1
        or args.batch_size < 1
        or not 0 < args.learning_rate < float("inf")
    ):
        parser.error("epochs, batch-size, learning-rate must be positive and finite")
    if not 0 <= args.seed < 2**32:
        parser.error("seed must be in [0, 2**32)")
    result = run(Config(args.seed, args.epochs, args.batch_size, args.learning_rate))
    payload = json.dumps(result, indent=2, allow_nan=False)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(payload + "\n", encoding="utf-8")
    print("Test MSE:", result["test_mse"])
    print("Saved:", args.output)


if __name__ == "__main__":
    main()
