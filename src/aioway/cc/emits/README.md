# Emitters

`Emit`: rule from `(observ, action)` to `ThunkOp`.

- `with rule.consider():` registers it.
- `emit` runs every rule whose `key` matches; `NotImplemented` passes to the next.

## Matching

A `key` is a tspec too: it matches if its CNF is a subset of the input's CNF.

```python
key    = float & shape          # Emitter expects this (covariant).
input  = float & shape & range  # Match, `range` is extra.
input  = int & shape            # No match, `float` is missing.
```

So the input is only broken into its CNF once, then each `key` is a subset check.

- Dtypes must be equal.
- Others (shape, range) only have to be there, with any value.
