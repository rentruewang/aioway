# Copyright (c) AIoWay Authors - All Rights Reserved

"The explainers as commands."

import torch
from torch import nn
from torch.utils import data as du

from aioway.cmds.cmds import func_cmd

from .attrs import CaptumAttrTask
from .concepts import CaptumConceptTask
from .influences import CaptumInfluenceTask

__all__ = ["explain_attr", "explain_concept", "explain_influence"]


@func_cmd()
def explain_attr(
    dset: du.Dataset,
    module: nn.Module,
    cfg: CaptumAttrTask.Strategy,
    batch_size: int = 256,
) -> torch.Tensor:
    "Each feature's attribution over `dset`, see `CaptumAttrTask`."

    return CaptumAttrTask(cfg, batch_size=batch_size)(dset, module)


@func_cmd()
def explain_concept(
    dset: du.Dataset,
    module: nn.Module,
    cfg: CaptumConceptTask.Strategy,
    concepts: dict[str, du.Dataset],
    random: du.Dataset,
    batch_size: int = 256,
) -> torch.Tensor:
    "Each concept's score per layer over `dset`, see `CaptumConceptTask`."

    task = CaptumConceptTask(cfg, concepts, random, batch_size=batch_size)
    return task(dset, module)


@func_cmd()
def explain_influence(
    dset: du.Dataset,
    module: nn.Module,
    cfg: CaptumInfluenceTask.Strategy,
    corpus: du.Dataset,
    batch_size: int = 256,
) -> torch.Tensor:
    "Each corpus example's influence on `dset`, see `CaptumInfluenceTask`."

    return CaptumInfluenceTask(cfg, corpus, batch_size=batch_size)(dset, module)
