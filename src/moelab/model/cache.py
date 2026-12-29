"""Bounded, request-local key/value storage for autoregressive inference."""

import torch


class LayerKVCache:
    """Store rotated keys and values before expanding the grouped KV heads."""

    def __init__(self, capacity: int):
        self.capacity = capacity
        self.length = 0
        self._keys: torch.Tensor | None = None
        self._values: torch.Tensor | None = None

    def append(self, k: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        start, end = self.length, self.length + k.size(2)
        if end > self.capacity:
            raise ValueError("KV cache capacity exceeded")
        shape = (k.size(0), k.size(1), self.capacity, k.size(3))
        if self._keys is None:
            self._keys = k.new_empty(shape)
            self._values = v.new_empty(shape)
        assert self._values is not None
        if (
            self._keys.shape != shape
            or self._keys.device != k.device
            or self._keys.dtype != k.dtype
        ):
            raise ValueError("KV cache batch, heads, device and dtype must stay fixed")
        self._keys[:, :, start:end].copy_(k)
        self._values[:, :, start:end].copy_(v)
        self.length = end
        return self._keys[:, :, :end], self._values[:, :, :end]

    @property
    def allocated_bytes(self) -> int:
        return sum(t.nbytes for t in (self._keys, self._values) if t is not None)
