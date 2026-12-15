# Copyright (c) AIoWay Authors - All Rights Reserved

"`Init` filling tensors from a `name -> tensor` mapping."

from collections import abc as cabc

import torch

from .bases import Init

__all__ = ["MapInit"]


class MapInit(Init):
    """
    Fills a tensor with the mapped tensor of the same name.

    Dtype is converted by `copy_`, shape must match.
    """

    weights: cabc.Mapping[str, torch.Tensor]
    "Looked up lazily, only by the names the module has."

    default: Init | None = None
    "For the names not in `weights`. `None` means raise `KeyError`."

    def init(self, name: str, tensor: torch.Tensor, /) -> None:
        if name in self.weights:
            saved = self.weights[name]

            # `copy_` would silently broadcast.
            if saved.shape != tensor.shape:
                raise ValueError(f"{name!r}: saved {saved.shape} != {tensor.shape}")

            tensor.copy_(saved)
        elif self.default is None:
            raise KeyError(name)
        else:
            self.default(name, tensor)
