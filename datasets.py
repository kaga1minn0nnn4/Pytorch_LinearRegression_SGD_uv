import numpy as np
import torch
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def load_diabetes_dataset() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    X, y = load_diabetes(return_X_y=True, scaled=False)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y.reshape(-1, 1), test_size=0.3, random_state=2021
    )
    # Fit both scalers on the training set only.
    scaler_X = StandardScaler().fit(X_train)
    scaler_y = StandardScaler().fit(y_train)
    X_train, X_test = scaler_X.transform(X_train), scaler_X.transform(X_test)
    y_train, y_test = scaler_y.transform(y_train), scaler_y.transform(y_test)
    return X_train, X_test, y_train, y_test


class BasicDataset(torch.utils.data.Dataset):
    def __init__(self, X: np.ndarray, y: np.ndarray) -> None:
        self.X = X
        self.y = y

    def __getitem__(self, idx: int) -> dict[str, np.ndarray]:
        return {"X": self.X[idx], "y": self.y[idx]}

    def __len__(self) -> int:
        return len(self.X)
