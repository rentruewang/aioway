# `Thunk`s

`aioway.ops` are first order operations on tensors (`aioway.t`).
TSpecs (`aioway.t.tspecs`) are the types / signatures of `Thunk`s.

Like SQL, `Thunk`s are trees that only exist on RHS.

An `Op` is a function (`nn.Module`, config in `__init__`, body in `forward`).
A `Thunk` is an `Op` applied lazily on args (`op.thunk(*args)`), `Thunk` args are its deps.

# Execution

Since we want to keep the design ergonomic,
every `Thunk` computes by evaluating its deps and calling its `Op`,
and we pretend it's a simple recursion on the dependencies.

But since it's not a simple tree, some execution should cache the `Thunk`'s output,
so that things are not evaluated multiple times.

This means we are using a double recursion, where `execute` and `__call__` calls each other.

Now, in the simplest case, `__call__` just calls `.execute`,
but in the deduplication case, `__call__` needs to check if an `.execute` has been called,
and then use the cached result. This ensures `.execute` is only called once,
but splits `__call__` into a check.

I have thought about whether to split into plain `.execute` and `.lookup`,
but since there is no way we know statically if this is the first call without a scheduler,
as the graph can be reassembled quickly and not all the executors use schedulers,
it's best to keep a signle entry point `__call__` and keep the lookup part dynamic.

# TSpec checks

`Thunk`s do not infer or check tspecs (gradual typing: unannotated is unchecked).
Under `with check_tspecs():` (forward pre / post hooks each `Op` registers), every `Op` call with a `__tspec_sign__`
has its args and return checked (on actual values, fake or real), eagerly or from a `Thunk`.
`NotImplemented` (default): unchecked. Outside the context nothing is checked.
`ThunkOp`: `FuncInputOp.tspec` per param, `returns` for the return.
`ModuleOp` is kept apart from `CallOp` for that: module calls are future enforcement points.

# Effects

Effect `Thunk`s (`EffectMixin`) return nothing and change state, e.g. params.
`sync()` are the tensors it uses in place (not deps; module `Thunk`s: their params).
Each `Thunk` gets a `__stamp__` (build order). `DagOpExec` runs `Thunk`s sharing a `sync` tensor
in stamp order, so a `Thunk` built after an optimizer step sees the new weights.
Other executors run deps on demand and only follow data dependencies.
