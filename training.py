import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


def train_model(
    model: nn.Module,
    dataset: TensorDataset,
    learning_rate: float,
    batch_size: int,
    epochs: int,
    seed: int,
) -> list[float]:
    """各エポックで、更新直前のバッチ損失をサンプル数で加重平均する。"""
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )
    optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate)
    criterion = nn.MSELoss()
    history = []
    model.train()
    for _ in range(epochs):
        total = 0.0
        for x, y in loader:
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(x)
        history.append(total / len(dataset))
    return history
