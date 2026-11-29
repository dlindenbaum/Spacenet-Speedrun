"""Environment shim for albu's 2018 SpaceNet 3 solution (PyTorch 0.3 code on PyTorch 1.10); his source is not edited.

PyTorch 0.3 had no 0-dim tensors: a scalar loss was a 1-element tensor, and his training loop reads it with
`loss.data.cpu().numpy()[0]`. From 0.4 on that raises IndexError, so 0-dim tensors are returned as shape-(1,) arrays.
Nothing else in his code calls .numpy() on a scalar.
"""
try:
    import torch

    _numpy = torch.Tensor.numpy

    def numpy(self, *a, **k):
        r = _numpy(self, *a, **k)
        return r.reshape(1) if r.ndim == 0 else r

    torch.Tensor.numpy = numpy
except ImportError:
    pass
