# Copyright (c) AIoWay Authors - All Rights Reserved

"Collate a batch of pytrees, leaf by leaf."

import dataclasses as dcls
import typing
from collections import abc as cabc

import tensordict as td
import torch

from .compat import tree_flatten, tree_unflatten

__all__ = ["PyTreeCollate", "DEFAULT_COLLATE"]


@dcls.dataclass(frozen=True)
class PyTreeCollate[T = typing.Any]:
    """
    Collate trees of the same spec into 1 tree of that spec.
    `is_leaf` decides the leaves (not decomposed further), `agg` combines the matching leaves.

    Usage::

        collate = PyTreeCollate(lambda x: isinstance(x, torch.Tensor), torch.stack)
        collate([(x0, {"a": a0}), (x1, {"a": a1})])  # (stack(x0, x1), {"a": stack(a0, a1)})
    """

    is_leaf: cabc.Callable[[typing.Any], bool]
    "If a node is a leaf, of type `T`."

    agg: cabc.Callable[[list[T]], T]
    "Combines the list of matching leaves, 1 per tree, into 1 leaf."

    def __call__(self, batch: cabc.Sequence, /) -> typing.Any:
        if not batch:
            raise ValueError("Needs at least 1 tree.")

        # Decompose.
        leaves, specs = zip(
            *(tree_flatten(tree, is_leaf=self.is_leaf) for tree in batch)
        )

        # Same spec.
        try:
            [spec] = {*specs}
        except ValueError:
            raise ValueError(f"Specs differ. Got {set(specs)}.") from None

        # Aggregate the matching leaves, 1 by 1.
        aggregated = []
        for same_pos in zip(*leaves):
            aggregated.append(self.agg(list(same_pos)))

        return tree_unflatten(aggregated, spec)


DEFAULT_COLLATE = PyTreeCollate(td.is_tensor_collection, torch.stack)
"Stack the matching leaves, tensor collections are kept whole s.t. their `batch_size` is stacked too."
