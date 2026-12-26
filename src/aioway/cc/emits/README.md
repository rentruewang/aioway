# Emitters

`Emit`: rule from `(observ, action)` to `Function`.

- `with rule.consider():` registers it.
- `emit` runs every rule whose `key` matches; `NotImplemented` passes to the next.

## Matching

A `key` has a tspec for `observ` and for `action`, checked separately.

Both are inputs of the emitter, so both are contravariant: a more specific tspec than the `key` is fine.
The output is not checked, e.g. nothing promises the range that `action` asks for.

Both the `key` and the input are broken into CNF, e.g. `a & (b | c)`.
It matches if every `&` clause of the `key` has a clause of the input that is a subset of it:

```python
key = float & (b | c)

float & (b | c) & d  # Match, `d` is extra.
float & b            # Match, `{b}` is a subset of `{b, c}`.
float & (b | d)      # No match, it could be `d`.
int & b              # No match, `float` is missing.
```

What is in the `key` is honored exactly: `[4]` only matches `[4]`.
So leave out what the emitter is flexible on, e.g. the shape for linear, and check it in `emit`.
