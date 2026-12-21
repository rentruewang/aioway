# `Cmd`s

Like SQL, `Cmd`s are sequentially executed.

The API: thin wrappers over the implementations.

- Plain SQL-like operators (e.g. `dedup`) go directly here.
- Compiler (emit, rewrite, diff) goes to `aioway.cc`.
- Machine learning (fit, distill, explain) goes to `aioway.ml`.
