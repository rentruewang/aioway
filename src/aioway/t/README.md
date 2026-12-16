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

## `devices`

`device_mode(device)` sets the default device of new tensors inside it (backed by `torch.device`).
Read it with `active_device()`, never from `torch` directly, so the backend can change.

`peak_memory(fn, *track)` runs `fn` in fake mode and returns the peak memory by kind.
`would_oom(fn, *track)` tells if that peak exceeds the budget (default: free memory of the device).
`track` are the modules, optimizers and tensors that live outside `fn`.

```python
with device_mode("cuda"):
    would_oom(lambda: step(batch), model, optim)
```
