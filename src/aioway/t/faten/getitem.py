# Copyright (c) AIoWay Authors - All Rights Reserved

import torch
from torch import ops

from .faten import Faten

__all__ = ["FatenIndexTensor"]


class FatenIndexTensor(Faten):
    OP = ops.aten.index.Tensor

    self: torch.Tensor
    indices: list[torch.Tensor | None]
