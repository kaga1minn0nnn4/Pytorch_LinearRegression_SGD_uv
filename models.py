import math

import torch
from torch import Tensor, nn


class MyLinear(nn.Module):
    """自作の線形層。重みの形状は nn.Linear と同じ (出力数, 入力数)。"""

    def __init__(self, in_features: int, out_features: int, bias: bool = True) -> None:
        super().__init__()
        bound = 1 / math.sqrt(in_features)
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        nn.init.uniform_(self.weight, -bound, bound)
        self.bias = nn.Parameter(torch.empty(out_features)) if bias else None
        if self.bias is not None:
            nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x: Tensor) -> Tensor:
        output = x @ self.weight.T
        return output if self.bias is None else output + self.bias
