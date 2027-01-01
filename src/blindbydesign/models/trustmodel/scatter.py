"""The two functions of torch-scatter that the model needs (dim=0, 1-D index), in plain PyTorch, with the same semantics:
sum and mean of the rows of src per index; positions with no entries get 0."""

import torch


def scatter_add(src, index, dim=0, dim_size=None, out=None):
    assert dim == 0 and index.dim() == 1 and out is None
    n = int(dim_size) if dim_size is not None else int(index.max()) + 1
    res = torch.zeros((n,) + tuple(src.shape[1:]), dtype=src.dtype, device=src.device)
    return res.index_add_(0, index, src)


def scatter_mean(src, index, dim=0, dim_size=None, out=None):
    res = scatter_add(src, index, dim, dim_size, out)
    cnt = torch.bincount(index, minlength=len(res)).clamp(min=1).to(src.dtype)
    return res / cnt.view(-1, *([1] * (src.dim() - 1)))
