from torch import nn, optim
from torch.utils import data


def train_model(
    model: nn.Module,
    dataset: data.Dataset,
    learning_rate: float,
    batch_size: int,
    epochs: int,
) -> None:
    optimizer = optim.SGD(model.parameters(), lr=learning_rate)
    for epoch in range(epochs):
        data_loader = data.DataLoader(
            dataset=dataset, batch_size=batch_size, shuffle=True
        )
        epoch_loss = 0.0
        for batch in data_loader:
            inputs, labels = batch["X"], batch["y"]
            inputs = inputs.float()
            labels = labels.float()
            model.zero_grad()
            outputs = model(inputs)
            mse_loss = nn.MSELoss()
            loss = mse_loss(outputs, labels)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * len(inputs)
        epoch_loss /= len(data_loader.dataset)
        print(f"Epoch {epoch + 1}/{epochs} - Loss: {epoch_loss}")
