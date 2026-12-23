# Emitters

`Emit`: rule from `(observ, action)` to `ThunkOp`.

- `with rule.consider():` registers it.
- `emit` tries every rule; `NotImplemented` passes to the next.
