# Faten

`Faten` stands for "fake aten": a typed argument record of a `torch` core `ATen` op, used in fake mode.

Why:

1. Extra properties (e.g. compute cost) without managing our own tensor class:
   `__torch_dispatch__` reuses `FakeTensorMode`.
2. Data dependent ops (e.g. boolean masking) are unsupported by `FakeTensorMode`,
   so we replace them with the worst case.

How:

- `faten.py`: `Faten`, one subclass per op, fields = the op's schema. `since` gates ops by `torch` version.
- `ir/`: the subclasses, one per core op.
- `muxes.py`: `FatenMux`, see below.
- `calls.py` (`FATEN_CALL`, `FatenThunk`), `flops.py` (`FATEN_FLOPS`), `reprs.py` (`FATEN_REPR`): the muxes.

## `FatenMux`

A `Faten` has no methods. Each "method" is a `FatenMux`, one handler per `Faten` class (visitor pattern),
so a new concern or backend is a new mux, not changes to 193 classes (or more).

- `mux(faten)`: the handler of `type(faten)`, else the unknown handler, else raise.
- `@mux.register(*classes)`: handler for exact classes (with an `OP`, once each).
- `@mux.unknown`: same as `register(FatenUnknown)`, for ops without a class and classes without a handler.
- `mux.implements_unknown`, `mux.unknown_ops`: whether the unknown handler exists, which ops still use it.

Extra method, e.g. memory:

```python
FATEN_MEMORY: FatenMux[int] = FatenMux("memory")

@FATEN_MEMORY.unknown
def _(faten: Faten) -> int:
    return 0

@FATEN_MEMORY.register(FatenMmDefault, FatenBmmDefault)
def _(f: FatenMmDefault | FatenBmmDefault) -> int:
    return f.self.shape[0] * f.mat2.shape[-1]
```
