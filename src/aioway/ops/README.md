# `Op`s

`aioway.ops` are first order operations on tensors (`aioway.t`).
TSpecs (`aioway.t.tspecs`) are the types / signatures of `Thunk`s.

Like SQL, `Thunk`s are trees that only exist on RHS.

An `Op` is a function (`nn.Module`, config in `__init__`, body in `forward`).
A `Thunk` is an `Op` applied lazily on args (`op.thunk(*args)`), `Thunk` args are its deps.

# TSpec checks

Since `TSpec`s are the types of `torch.Tensor`s, we put them into a signature: `__tspec_sign__`.

Since we adopt the idea of gradual typing,
as there is very little gain in typing every single op down to aten IRs,
`__tspec_sign__`s are allowed to return `NotImplemented`,
at which point the checks are disabled.

# Execution (`Thunk`s)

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

# Effects

`Thunk`s are easy when they are pure. Effect limit our options of traversal.
Therfore, `Thunk`s define a synchronization set: `sync()` that is an iterable of tensors,
matched by id, and assumed to have been modified by the `Thunk`s.

This way, every `Thunk` touching the same tensors would be executed in the correct order,
as we add implicit edge to the schedulers during DAG execution.
