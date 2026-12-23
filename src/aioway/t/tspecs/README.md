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

`TSpec` (con)
Combine tspecs with `&`, `|`, `~`. `tspec.extract(cls)` gets the first `cls` that always holds, or `None`.
It reads the conjunctive normal form (`cnf`), so a fact shared by both sides of an `|` is found too.
