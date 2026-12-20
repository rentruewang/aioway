# Copyright (c) AIoWay Authors - All Rights Reserved

"The executors that execute each `Thunk` in a DAG at most once."

import contextlib as ctxl
import dataclasses as dcls
import graphlib
import typing
from collections import abc as cabc

from aioway.ops.ops import Thunk

from .execs import OpExec, set_executor
from .reqs import TSpecReqs

__all__ = ["DagSchedule", "DagOpExec"]


class DagSchedule(typing.Protocol):
    """
    Orders the `Thunk`s under a `Thunk` (inclusive) for `DagOpExec`.

    Each `Thunk` appears once, after all of its dependencies.
    """

    def __call__(self, op: Thunk, /) -> list[Thunk]: ...


def _topo_sort(op: Thunk) -> list[Thunk]:
    "The `Thunk`s under `op` (inclusive), each once, dependencies (and earlier `sync` users) first."

    # Collect `Thunk`s, each once.
    ops: set[Thunk] = set()

    def collect(node: Thunk) -> None:
        if node in ops:
            return

        ops.add(node)
        for dep in node.__deps__:
            collect(dep)

    collect(op)

    # Build the dependency graph.
    graph = {node: list(node.__deps__) for node in ops}

    # If a new tensor in `sync` is already seen in `last`: add an edge.
    last: dict[int, Thunk] = {}
    for node in sorted(ops, key=lambda n: n.__stamp__):

        for tensor_id in {id(t) for t in node.sync()}:
            if tensor_id in last:
                graph[node].append(last[tensor_id])

            last[tensor_id] = node

    # Sort.
    return list(graphlib.TopologicalSorter(graph).static_order())


@dcls.dataclass
class DagOpExec(OpExec):
    """
    Executes the DAG under a `Thunk` in the order given by `schedule`.
    The default schedule also orders `Thunk`s sharing a `sync` tensor by build order (`__stamp__`),
    other executors run deps on demand and do not.

    Each `Thunk.execute` is called exactly once, in order.

    A result is freed once its last consumer is done.
    """

    schedule: DagSchedule = _topo_sort
    "Orders the `Thunk`s to execute."

    _results: dict[Thunk, typing.Any] = dcls.field(
        default_factory=dict, init=False, repr=False
    )
    "The computed results, kept until last consumer has used it."

    _consumers: dict[Thunk, int] = dcls.field(
        default_factory=dict, init=False, repr=False
    )
    "Remaining times each result will be looked up."

    def __call__(self, op: Thunk) -> typing.Any:
        order = self.schedule(op)

        # Each `Thunk` is looked up once per consumer.
        for node in order:
            for dep in node.__deps__:
                self._consumers[dep] = self._consumers.get(dep, 0) + 1

        try:
            return self._execute_in_order(order, op)
        finally:
            self._results = {}
            self._consumers = {}

    def _execute_in_order(self, order: list[Thunk], op: Thunk) -> typing.Any:
        reqs = TSpecReqs.collect(op)

        # Only need to look up because it's in order already with dag.
        with set_executor(self.lookup):
            for node in order:
                result = node.execute()

                # Checked once, against every consumer's requirement.
                reqs.check_result(node, result)
                self._results[node] = result

        return self._results[op]

    def lookup(self, op: Thunk) -> typing.Any:
        """
        The temporary executor during `__call__`, looking up computed results.

        A result is freed once its last consumer is done.
        """

        result = self._results[op]
        self._consumers[op] -= 1

        if self._consumers[op] == 0:
            del self._results[op]
            del self._consumers[op]

        return result

    @classmethod
    @ctxl.contextmanager
    def enable(cls) -> cabc.Generator[typing.Self]:
        """
        Use a new `DagOpExec` as the executor within the block.
        """

        dag = cls()

        with set_executor(dag):
            yield dag
