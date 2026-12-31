# `Op`s

`aioway.ops` are first order operations on tensors (`aioway.t`).
TSpecs (`aioway.t.tspecs`) are the types / signatures of `Thunk`s.

Like SQL, `Thunk`s are trees that only exist on RHS.

An `Op` is a function (`nn.Module`, config in `__init__`, body in `forward`).
A `Thunk` is an `Op` applied lazily on args (`thunk(op, *args)`), `Thunk` args are its deps.

# TSpec checks

Since `TSpec`s are the types of `torch.Tensor`s, we put them into a signature: `__tspec_sign__`.

Since we adopt the idea of gradual typing,
as there is very little gain in typing every single op down to aten IRs,
`__tspec_sign__`s are allowed to return `NotImplemented`,
at which point the checks are disabled.

# Execution (`Func`)

A `Func` is a list of `Thunk`s, run in order, each exactly once. The last one is the return.

- `func_from_thunk(output)`: traced, everything `output` depends on, in post order.
- `func_from_lines(lines)`: the list as is, also runs lines that `output` doesn't depend on.

Results are freed after the last line reading them.

# Effects

`Thunk`s are easy when they are pure. Effect limit our options of traversal.
Therefore, `Op`s define a synchronization set: `sync()` that is an iterable of tensors,
matched by id, and assumed to have been modified by the `Op`s.
Inputs are excluded, since they are explicit dependencies.

It is not used yet, as execution is linear.
