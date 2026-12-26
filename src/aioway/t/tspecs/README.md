# `aioway.t.tspecs`

Check `TSpec` class doc.

`TSpec`s are:

- Contracts: Value constraints.
- Tags: Provide info to the values.

## Example

```python
import torch

from aioway.t import family_of, float_range_tspec, range_of, shape_of, sized_tspec

# 3 floats in `[0, 1]` per example.
tspec = sized_tspec(3, inner=float_range_tspec(0, 1))

# Check values. Dims in front are batch.
assert torch.rand(8, 3) in tspec
assert torch.rand(8, 4) not in tspec

# Read it back.
assert shape_of(tspec) == (3,)
assert family_of(tspec) == "float"
assert range_of(tspec) == (0, 1)

# Combine.
either = tspec | sized_tspec(4)
assert torch.rand(8, 4) in either
```

## Enforcement

`Op`s do not check tspecs: they are optional, and mostly unused, so the checks are removed for now.

Some places do need them, e.g. HF inputs / outputs, and `OpDset` (later).
They come back in a generic way, likely as an optional attribute on `Op` (not `Thunk`).

## Logic

`TSpec`s are like booleans. So they can be combined with `&` `|` `~`.
They can be simplified into CNF by `cnf` function.

`extract(tspec, cls)` extracts from the CNF: the first part that is a `cls`, or `None`.
So a part shared by both sides of an `|` is found too.

## Composition

Each contract or tag is its own `TSpec`, chained with `&`.
E.g. `int_range_tspec(0, 9)` is `TensorTSpec() & DTypeTSpec("int") & LowerTSpec(0) & UpperTSpec(9)`.

To add one, subclass `TSpec`: `is_in` checks the value for a contract, and returns `True` for a tag.

To get one back, use `extract(tspec, LowerTSpec)`, or an accessor (`accessors.py`), e.g. `lower_of(tspec)`.
