# Emitters

`Emit`: rule from `(observ, action)` to `ThunkOp`.

- `with rule.consider():` registers it.
- `key` is what the tspecs must have, e.g. `float_tensor_tspec() & shape_tspec()`. More is fine.
- `emit` runs every rule whose `key` matches; `NotImplemented` passes to the next.
