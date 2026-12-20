# `aioway.t.tspecs`

## Enforcement

`Op`s do not check tspecs: they are optional, and mostly unused, so the checks are removed for now.

Some places do need them, e.g. HF inputs / outputs, and `OpDset` (later).
They come back in a generic way, likely as an optional attribute on `Op` (not `Thunk`).
