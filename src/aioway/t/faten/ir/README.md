# Torch's `ir` adaptor

One typed `Faten` class per core `ATen` overload (`torch.Tag.core`), named `Faten` + op + overload (e.g. `FatenMmDefault`).

Each class only holds `OP` and the schema's arguments as fields, for typing and to check `torch` hasn't changed the schema.
Behavior lives in the `FatenMux`es.

- Shared fields go in `_bases.py`.
- New op in a newer `torch`: `OP = since(TorchVersion(...), lambda: ops.aten.foo.default)`.
- `tests/t/faten/test_coverage.py` fails when the classes and the core ops differ.
