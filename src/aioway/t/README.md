# `aioway.t`

This is a set of tensor related utilities used by `aioway`.

This package contains utilities for anything related to a single batch of volatile data.

## `TList` vs `TArr`

- `TList`: a loose collection of tensors, each tensor is one item, shapes may differ.
- `TArr`: `torch.cat` of chunks without copying, each row is one item, shapes match outside dim 0.

```python
TList([torch.zeros(3), torch.zeros(3), torch.zeros(1)])  # len 3, items are the tensors
TArr([torch.zeros(3, 5), torch.zeros(3, 5), torch.zeros(1, 5)])  # len 7, items have shape [5]
TArr([torch.zeros(3, 5), torch.zeros(1, 4)])  # ValueError, `shape[1:]` differs
```
