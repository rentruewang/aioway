# Emitters

`Emit`: rule from `(observ, action)` to `ThunkOp`, indexed by `EmitKey(observ.strip_value(), action.strip_value())`.

- Each rule owns its key: `key` property, or `@emitter_function(key)`.
- `with rule.consider():` registers it.
- `emit` tries the rules under the key; `NotImplemented` passes to the next.
