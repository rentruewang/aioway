# `Thunk`s

`aioway.ops` are first order operations on tensors (`aioway.t`).
TSpecs (`aioway.t.tspecs`) are the types / signatures of `Thunk`s.

Like SQL, `Thunk`s are trees that only exist on RHS.

# Execution

Since we want to keep the design ergonomic,
every `Thunk` defines its own computation as a method,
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

Each `Thunk` declares `__required_tspecs__`, the `TSpec` it requires of each of `__deps__`.

No static check (no subtyping), requirements are checked on run time, in 2 passes:

1. `TSpecReqs.collect` collects, for each producer `Thunk`,
   what its consumers require of it.
2. `TSpecReqs.check` checks a producer's result against its own `__tspec__`,
   and every requirement collected for it, right after it's executed.

`TSpecCheckOpExec` does both, and is the default executor.
Use `disable_tspec_checks` to execute without them.

# Effects

A `Thunk` is an effect if `is_effect` (changes state, e.g. params): never pure.
`sync()` are the tensors it uses in place (not deps; module `Thunk`s: their params).
Each `Thunk` gets a `__stamp__` (build order). `DagOpExec` runs `Thunk`s sharing a `sync` tensor
in stamp order, so a `Thunk` built after an optimizer step sees the new weights.
Other executors run deps on demand and only follow data dependencies.
