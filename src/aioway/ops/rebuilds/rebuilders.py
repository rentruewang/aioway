# Copyright (c) AIoWay Authors - All Rights Reserved

"Rebuilds an `nn.Module`."

import contextlib as ctxl
import dataclasses as dcls

import loguru as L
import torch
from torch import nn

from aioway._utils import AnyDict, any_dict
from aioway.t import is_real_tensor

from .bases import Init, InitError, NoInit

__all__ = ["ModuleRebuilder"]


# Rebuilder ====


@dcls.dataclass(frozen=True)
class ModuleRebuilder:
    """
    Copy a module with fresh tensors from the current context, filled by `init`.

    Fresh means allocated under the active fake mode, default device, etc.
    The source module is never modified.
    Tensors shared between submodules (tied weights) stay shared in the copy.
    """

    init: Init = dcls.field(default_factory=NoInit)
    "The initialization strategy, applied in place to every parameter and buffer."

    def __call__[T: nn.Module](self, module: T, /) -> T:
        return self._replace_param_memo(module).replace(module)

    def _replace_param_memo(
        self, module: nn.Module
    ) -> AnyDict[torch.Tensor, torch.Tensor]:
        """
        Get the replacement memo for the tensors of the module.
        """

        memo: AnyDict[torch.Tensor, torch.Tensor] = any_dict()

        for name, param in module.named_parameters():
            L.logger.trace("Rebuilding parameter {}", name)
            memo[param] = nn.Parameter(
                self._new_like(name, param),
                requires_grad=param.requires_grad,
            )

        for name, buf in module.named_buffers():
            L.logger.trace("Rebuilding buffer {}", name)
            memo[buf] = self._new_like(name, buf)

        return memo

    def _new_like(self, name: str, tensor: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            new = _empty_like(tensor)

            # Fake tensors have no data.
            if not is_real_tensor(new):
                return new

            with self._init_guard(name, tensor):
                self.init(name, new)

            return new

    @ctxl.contextmanager
    def _init_guard(self, name: str, tensor: torch.Tensor):
        "Re-raise init failures as `InitError`, naming the tensor."

        try:
            yield
        except Exception as e:
            raise InitError(
                f"{self.init!r} failed on {name!r} "
                f"(shape={tuple(tensor.shape)}, dtype={tensor.dtype})"
            ) from e


# Helpers ====


def _empty_like(tensor: torch.Tensor) -> torch.Tensor:
    """
    Since `torch.empty_like` on a fake tensor would return a fake tensor,
    this should respect the current fake mode set in `aioway`.
    """

    return torch.empty(
        tensor.shape,
        device=tensor.device,
        dtype=tensor.dtype,
        layout=tensor.layout,
    )
