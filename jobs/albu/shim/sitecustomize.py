"""Environment shim for albu's 2018 SpaceNet 3 solution (PyTorch 0.3 code on PyTorch 1.10); his source is not edited.

Two PyTorch 0.3 behaviours his code relies on are restored:
* No 0-dim tensors: a scalar loss was a 1-element tensor, read with `loss.data.cpu().numpy()[0]`. From 0.4 on that
  raises IndexError, so 0-dim tensors are returned as shape-(1,) arrays. Nothing else in his code calls .numpy()
  on a scalar.
* `Variable(x, volatile=True)` switched gradient tracking off for everything computed from x (validation and test
  inference); from 0.4 on the flag is ignored. Here `volatile=` sets torch.set_grad_enabled(not volatile), which his
  loops pass on every batch (`volatile=not training`), so training tracks gradients and evaluation does not.
  Results are identical either way; without it, full-tile inference keeps four autograd graphs per batch.
"""
try:
    import torch

    _numpy = torch.Tensor.numpy

    def numpy(self, *a, **k):
        r = _numpy(self, *a, **k)
        return r.reshape(1) if r.ndim == 0 else r

    torch.Tensor.numpy = numpy

    _Variable = torch.autograd.Variable

    class _Meta(type):
        def __instancecheck__(cls, other):
            return isinstance(other, torch.Tensor)

        def __getattr__(cls, name):  # torch itself uses Variable._execution_engine etc.
            return getattr(_Variable, name)

        def __call__(cls, data, *a, **k):
            if "volatile" in k:
                torch.set_grad_enabled(not k.pop("volatile"))
            return _Variable(data, *a, **k)

    class Variable(metaclass=_Meta):
        pass

    torch.autograd.Variable = Variable
except ImportError:
    pass
