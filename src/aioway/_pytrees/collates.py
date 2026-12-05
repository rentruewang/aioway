# Copyright (c) AIoWay Authors - All Rights Reserved

"Collate a batch of pytrees, leaf by leaf."

import dataclasses as dcls
import typing
from collections import abc as cabc

import torch

from .compat import tree_flatten, tree_unflatten

__all__ = ["PyTreeCollate", "DEFAULT_COLLATE"]


@dcls.dataclass(frozen=True)
class PyTreeCollate:
    """
    Collate trees of the same spec into 1 tree of that spec.
    `agg` combines the matching leaves of every tree, e.g. `torch.stack`.
    A leaf that is `None` in every tree stays `None`.

    Usage::

        collate = PyTreeCollate(torch.stack)
        collate([(x0, {"a": a0}), (x1, {"a": a1})])  # (stack(x0, x1), {"a": stack(a0, a1)})
    """

    agg: cabc.Callable[[list[torch.Tensor]], torch.Tensor]
    "Combines the list of matching leaves, 1 per tree, into 1 leaf."

    def __call__(self, batch: cabc.Sequence, /) -> typing.Any:
        if not batch:
            raise ValueError("Needs at least 1 tree.")

        # Decompose.
        leaves, specs = zip(*(tree_flatten(tree) for tree in batch))

        # Same spec.
        try:
            [spec] = {*specs}
        except ValueError:
            raise ValueError(f"Specs differ. Got {set(specs)}.") from None

        # Aggregate the matching leaves, then reconstruct.
        return tree_unflatten([self._agg_leaves(list(ls)) for ls in zip(*leaves)], spec)

    def _agg_leaves(self, leaves: list) -> torch.Tensor | None:
        if all(leaf is None for leaf in leaves):
            return None

        return self.agg(leaves)


DEFAULT_COLLATE = PyTreeCollate(torch.stack)
"Stack the matching leaves, e.g. rows into a batch."
