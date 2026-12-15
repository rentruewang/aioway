# Copyright (c) AIoWay Authors - All Rights Reserved

"""
Glue = reshapes only: adjacent dims merge (k -> 1) or split (1 -> k).

The config of the glue is decided by the shapes, no search.
"""

import math
from collections import abc as cabc

from torch import nn

from aioway.cmds.cmds import func_cmd
from aioway.ops import Op, wrap_nn_op
from aioway.t import KindDomain

__all__ = ["GlueError", "reshape_groups", "glue_modules", "glue"]


class GlueError(ValueError):
    "No reshape glue between the shapes."


type Group = tuple[tuple[int, int], tuple[int, int]]
"`(src_start, src_end), (dst_start, dst_end)`, ends exclusive."


def reshape_groups(src: cabc.Sequence[int], dst: cabc.Sequence[int]) -> list[Group]:
    """
    The finest groups of adjacent dims with equal products, left to right.

    Raises:
        GlueError: Different `numel`, zero dims, or a group is neither a merge nor a split.
    """

    src, dst = tuple(src), tuple(dst)

    if 0 in src or 0 in dst:
        raise GlueError(f"Zero dims: {src} -> {dst}.")

    if math.prod(src) != math.prod(dst):
        raise GlueError(f"Different numel: {src} -> {dst}.")

    groups: list[Group] = []
    i = j = 0

    while i < len(src) and j < len(dst):
        si, sj = i, j
        a, b = src[i], dst[j]
        i, j = i + 1, j + 1

        # Equal total `numel`, so neither side runs out before the products meet.
        while a != b:
            if a < b:
                a, i = a * src[i], i + 1
            else:
                b, j = b * dst[j], j + 1

        groups.append(((si, i), (sj, j)))

    # Trailing 1s join the last group.
    if groups:
        (si, _), (sj, _) = groups[-1]
        groups[-1] = (si, len(src)), (sj, len(dst))
    elif src != dst:
        raise GlueError(f"Scalar glue unsupported: {src} -> {dst}.")

    for (si, ei), (sj, ej) in groups:
        if _nontrivial(src[si:ei]) > 1 and _nontrivial(dst[sj:ej]) > 1:
            raise GlueError(
                f"Not a merge or split: {src[si:ei]} -> {dst[sj:ej]} in {src} -> {dst}."
            )

    return groups


def glue_modules(src: cabc.Sequence[int], dst: cabc.Sequence[int]) -> list[nn.Module]:
    """
    `Flatten` / `Unflatten`s from `src` to `dst`, both without the batch dims.

    Negative dims, s.t. any batch dims work.
    Left to right: the dims right of the current group are untouched, so their negative indices hold.
    """

    src, dst = tuple(src), tuple(dst)
    modules: list[nn.Module] = []

    for (si, ei), (sj, ej) in reshape_groups(src, dst):
        if src[si:ei] == dst[sj:ej]:
            continue

        # The group's last dim, negative, before and after the flatten.
        last = ei - 1 - len(src)

        if ei - si > 1:
            modules.append(nn.Flatten(si - len(src), last))

        if ej - sj > 1:
            modules.append(nn.Unflatten(last, dst[sj:ej]))

    return modules


@func_cmd()
def glue(input: Op, src: KindDomain, dst: KindDomain) -> Op:
    """
    Reshape the output of `input` from `src` to `dst`, `input` itself if no glue needed.

    Only shapes are glued; dtypes, ranges etc. are not checked.
    """

    op = input

    for module in glue_modules(src.shape.torch(), dst.shape.torch()):
        op = wrap_nn_op(module, op)

    return op


def _nontrivial(dims: cabc.Sequence[int]) -> int:
    return sum(d != 1 for d in dims)
