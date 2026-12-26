# Copyright (c) AIoWay Authors - All Rights Reserved

"An input and its target."

import tensordict as td
import torch

from .items import TDictTSpec, tdict_tspec
from .tspecs import TSpec

__all__ = ["Pair", "pair_tspec"]


class Pair(td.TensorClass):
    "An input and its target: what a split gives."

    input: torch.Tensor
    "What the model sees."

    target: torch.Tensor
    "What the model should predict from `input`."


def pair_tspec(input: TSpec, target: TSpec) -> TDictTSpec:
    "A `Pair`'s fields: `input` and `target` in these tspecs."

    return tdict_tspec({"input": input, "target": target})
