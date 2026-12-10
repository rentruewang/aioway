# `aioway.t`

This is a set of tensor related utilities used by `aioway`.

This package contains utilities for anything related to a single batch of volatile data.

## `T` prefix = homogeneous tensor container

- **`T*`**: decomposes to only tensors, stored homogeneously: items share batch dims, can be batched / stacked.
  E.g. `TensorDictBase`, `TensorClass`, `TSet`, `TNode`, `TDictList`, `TCat`; domains `TDictDomain`, `TClassDomain`.
- **No `T`**: loose collection, a plain tuple / dict of tensors. NOT homogeneous, not even the same batch.
  Domains `TupleDomain`, `DictDomain` (under `CollectionDomain`).

## `TCat`

`torch.cat` of chunks without copying, each row is one item, shapes match outside dim 0.
Generic over the item: `torch.Tensor`, `td.TensorDictBase` or `td.TensorClass`.

```python
TCat([torch.zeros(3, 5), torch.zeros(3, 5), torch.zeros(1, 5)])  # len 7, items have shape [5]
TCat([torch.zeros(3, 5), torch.zeros(1, 4)])  # ValueError, `shape[1:]` differs
```
