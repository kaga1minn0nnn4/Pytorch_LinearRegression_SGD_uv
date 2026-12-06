import numpy as np
import torch


def evaluate_model(
    model: torch.nn.Module, X_test: np.ndarray, y_test: np.ndarray
) -> None:
    X_test_tensor = torch.from_numpy(X_test).float()
    yhat = model.forward(X_test_tensor).detach().numpy()
    mse = np.mean(np.power(yhat - y_test, 2))
    print("Test MSE:", mse)
