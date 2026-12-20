# `Thunk`s

`aioway.ops` are first order operations on tensors (`aioway.t`).
TSpecs (`aioway.t.tspecs`) are the types / signatures of `Thunk`s.

Like SQL, `Thunk`s are trees that only exist on RHS.

An `Op` is a function (an `nn.Module`: config in `__init__`, body in `forward`), callable eagerly.
`op.thunk(*args, **kwargs)` applies it lazily: a `Thunk` (`op`, `args`, `kwargs`), the only `Thunk` class.
`Thunk`s in `args` / `kwargs` (any pytree) are its deps.

# Execution

Since we want to keep the design ergonomic,
every `Thunk` computes `op(*evaluated args)`,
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
Only bound values are checked, against `FuncInputOp.tspec` when an `OpFunc` is called.
Checks at signatures (enforcement points) come later.

# Effects

Effect `Op`s (`EffectMixin`) return nothing and change state, e.g. params.
`sync()` are the tensors an `Op` uses in place (not args; default: its own params).
Each `Thunk` gets a `__stamp__` (build order). `DagOpExec` runs `Thunk`s sharing a `sync` tensor
in stamp order, so a `Thunk` built after an optimizer step sees the new weights.
Other executors run deps on demand and only follow data dependencies.
