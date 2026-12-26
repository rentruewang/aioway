# `aioway.t.tspecs`

Check `TSpec` class doc.

`TSpec`s are:

- Contracts: Value constraints.
- Tags: Provide info to the values.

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
