# `eda`

Compile a plan with holes between fixed models into an `Op` tree.

## Why glue is only reshapes

The domain of an `Op` depends on its config (e.g. `Unflatten(dim, sizes)`),
so `Op`s cannot be looked up by domain, and filling a hole is program synthesis.

- General program synthesis is undecidable.
- Bounding the length makes it decidable, but the search is exponential, and there are usually many answers.

So glue is only reshapes that merge (k -> 1) or split (1 -> k) adjacent dims:

- Reshapes compose into one reshape, so a hole is one `Op` with both ends fixed.
- The config is read from the two shapes, so there is no search.
- Anything else (casts, permutes, softmax) goes in the plan explicitly.
