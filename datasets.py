import numpy as np
import torch
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch import Tensor


def standardize(train: np.ndarray, test: np.ndarray) -> tuple[Tensor, Tensor]:
    scaler = StandardScaler().fit(train)
    return (
        torch.tensor(scaler.transform(train), dtype=torch.float32),
        torch.tensor(scaler.transform(test), dtype=torch.float32),
    )


def load_diabetes_dataset(seed: int = 2021) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    # sklearn の既定値では全件を使って説明変数がスケーリングされる。
    x, y = load_diabetes(return_X_y=True, scaled=False)
    x_train, x_test, y_train, y_test = train_test_split(
        x, y.reshape(-1, 1), test_size=0.3, random_state=seed
    )
    return (*standardize(x_train, x_test), *standardize(y_train, y_test))
