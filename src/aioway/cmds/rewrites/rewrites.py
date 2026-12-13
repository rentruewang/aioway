# Copyright (c) AIoWay Authors - All Rights Reserved

"The rewriter module, on `Op` trees."

import abc
import typing

from aioway.cmds.cmds import func_cmd
from aioway.ops import Op, OpFunc

__all__ = ["rewrite", "OpRewriteRule"]


class OpRewriteRule(typing.Protocol):
    @abc.abstractmethod
    def __call__(self, root: Op, /) -> Op:
        "The rewritten tree, or `NotImplemented` if the rule applies nowhere."
        raise NotImplementedError


@func_cmd()
def rewrite(model: OpFunc, /, *, using: OpRewriteRule) -> OpFunc:
    """
    A new `OpFunc` rewritten by `using`, `model` is left as is (to diff against).

    A `LookupError` would be raised if the rule applies nowhere.
    """

    if (output := using(model.output)) is NotImplemented:
        raise LookupError(f"{using} applies nowhere.")

    return OpFunc(output, model.__name__)
