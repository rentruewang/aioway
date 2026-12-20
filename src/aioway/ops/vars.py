# Copyright (c) AIoWay Authors - All Rights Reserved


import torch

from .ops import Op

__all__ = ["ValueOp", "TensorOp"]


class ValueOp[T](Op[T]):
    "Returns `value`, any value."

    def __init__(self, value: T) -> None:
        super().__init__()
        self.value = value

    def forward(self) -> T:
        return self.value


class TensorOp(Op[torch.Tensor]):
    "Returns `tensor`."

    def __init__(self, tensor: torch.Tensor) -> None:
        super().__init__()
        self.tensor = tensor

    def forward(self) -> torch.Tensor:
        return self.tensor
