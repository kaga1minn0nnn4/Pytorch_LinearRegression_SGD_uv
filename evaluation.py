import torch
from torch import Tensor, nn


@torch.inference_mode()
def evaluate_model(model: nn.Module, x: Tensor, y: Tensor) -> float:
    """標準化した目的変数に対するテスト MSE を返す。"""
    model.eval()
    return nn.functional.mse_loss(model(x), y).item()
