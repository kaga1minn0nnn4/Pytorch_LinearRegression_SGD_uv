import numpy as np
import pytest
import torch

from datasets import BasicDataset, load_diabetes_dataset
from evaluation import evaluate_model
from models import MyLinear
from training import train_model


def test_data_split() -> None:
    x, xt, y, yt = load_diabetes_dataset()
    assert x.shape == (309, 10) and xt.shape == (133, 10)
    assert y.shape == (309, 1) and yt.shape == (133, 1)
    np.testing.assert_allclose(x.mean(axis=0), 0, atol=1e-10)
    np.testing.assert_allclose(y.mean(), 0, atol=1e-10)


def test_dataset_keeps_pairs() -> None:
    data = BasicDataset(np.array([[1, 2], [3, 4]]), np.array([[5], [6]]))
    assert len(data) == 2
    np.testing.assert_array_equal(data[1]["X"], [3, 4])
    np.testing.assert_array_equal(data[1]["y"], [6])


@pytest.mark.parametrize("bias, expected", [(False, 8.0), (True, 9.0)])
def test_linear_output(bias: bool, expected: float) -> None:
    model = MyLinear(2, 1, bias=bias)
    with torch.no_grad():
        model.weight.fill_(2.0)
        if model.bias is not None:
            model.bias.fill_(1.0)
    actual = model(torch.tensor([[1.0, 3.0]]))
    torch.testing.assert_close(actual, torch.tensor([[expected]]))


def test_training_updates_weight() -> None:
    model = MyLinear(1, 1, bias=False)
    with torch.no_grad():
        model.weight.zero_()
    data = BasicDataset(np.array([[1.0]]), np.array([[2.0]]))
    train_model(model, data, learning_rate=0.1, batch_size=1, epochs=1)
    assert model.weight.item() == pytest.approx(0.4)


def test_evaluation_prints_mse(capsys: pytest.CaptureFixture[str]) -> None:
    evaluate_model(torch.nn.Identity(), np.array([[1.0], [3.0]]), np.zeros((2, 1)))
    assert capsys.readouterr().out.strip() == "Test MSE: 5.0"
