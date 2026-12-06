import numpy as np
import pytest
import torch
from torch import nn
from torch.utils.data import TensorDataset

from datasets import load_diabetes_dataset, standardize
from evaluation import evaluate_model
from main import Config, run
from models import MyLinear
from training import train_model


def test_scaler_uses_only_training_rows() -> None:
    train, test = standardize(np.array([[1.0], [3.0]]), np.array([[101.0]]))
    torch.testing.assert_close(train, torch.tensor([[-1.0], [1.0]]))
    torch.testing.assert_close(test, torch.tensor([[99.0]]))


def test_dataset() -> None:
    x, xt, y, yt = load_diabetes_dataset()
    assert x.shape == (309, 10) and xt.shape == (133, 10)
    assert y.shape == (309, 1) and yt.shape == (133, 1)
    for tensor in (x, y):
        torch.testing.assert_close(
            tensor.mean(0), torch.zeros(tensor.size(1)), atol=1e-6, rtol=0
        )


@pytest.mark.parametrize("bias", [False, True])
def test_linear_matches_pytorch(bias: bool) -> None:
    custom = MyLinear(3, 2, bias=bias)
    reference = nn.Linear(3, 2, bias=bias)
    custom.load_state_dict(reference.state_dict())
    x = torch.randn(4, 3)
    torch.testing.assert_close(custom(x), reference(x))
    custom(x).sum().backward()
    reference(x).sum().backward()
    for actual, expected in zip(
        custom.parameters(), reference.parameters(), strict=True
    ):
        torch.testing.assert_close(actual.grad, expected.grad)


def test_partial_batch_is_weighted_by_size() -> None:
    dataset = TensorDataset(torch.zeros(3, 1), torch.tensor([[1.0], [2.0], [3.0]]))
    model = MyLinear(1, 1, bias=False)
    history = train_model(model, dataset, 0.01, 2, 1, 42)
    assert history == pytest.approx([14 / 3])


def test_evaluation() -> None:
    model = nn.Identity()
    assert evaluate_model(model, torch.tensor([[1.0], [3.0]]), torch.zeros(2, 1)) == 5
    assert not model.training


def test_reproducible_comparison() -> None:
    result = run(Config())
    assert result == run(Config())
    scores = result["test_mse"]
    assert scores["MyLinear"] == pytest.approx(scores["nn.Linear"], abs=1e-6)
    assert all(0 < value < 1 for value in scores.values())
    for losses in result["train_mse"].values():
        assert len(losses) == 25
        assert losses[-1] < losses[0]
