"""Thin array backend so the same model code runs on NumPy (CPU) and PyTorch (CPU or CUDA GPU).

Element-wise maths goes through ``be.xp`` (``numpy`` or ``torch``), which share
names for the functions used here (exp, log10, sqrt, sin, cos, arcsin, clip,
where, ...). Anything whose API differs - random numbers, segment reductions,
transfers - is a method on the backend.
"""
from __future__ import annotations

import time

import numpy as np
from scipy.special import ndtr as _np_ndtr


class NumpyBackend:
    name = "numpy"
    device = "cpu"

    def __init__(self, seed: int = 0, dtype: str = "float32"):
        self.xp = np
        self.dtype = np.dtype(dtype)
        self.rng = np.random.default_rng(seed)

    # transfers ----------------------------------------------------------
    def asarray(self, x, dtype=None):
        return np.asarray(x, dtype=dtype or self.dtype)

    def asint(self, x):
        return np.asarray(x, dtype=np.int64)

    def to_numpy(self, a):
        return np.asarray(a)

    def sync(self):
        pass

    # maths --------------------------------------------------------------
    def ndtr(self, a):
        return _np_ndtr(a).astype(self.dtype, copy=False)

    def zeros(self, shape):
        return np.zeros(shape, dtype=self.dtype)

    def arange(self, n):
        return np.arange(n, dtype=np.int64)

    def cumsum(self, a):
        return np.cumsum(a)

    def sum(self, a, axis=None):
        return a.sum(axis=axis)

    # random -------------------------------------------------------------
    def poisson(self, lam, n):
        return self.rng.poisson(lam, n).astype(np.int64)

    def uniform(self, n):
        return self.rng.random(n, dtype=np.float64 if self.dtype == np.float64 else np.float32)

    def beta(self, a, b):
        return self.rng.beta(a, b).astype(self.dtype, copy=False)

    # indexing / segment reductions -------------------------------------
    def searchsorted(self, sorted_a, v):
        return np.searchsorted(sorted_a, v, side="right")

    def repeat(self, values, counts):
        return np.repeat(values, counts)

    def segment_sum(self, idx, vals, n, counts=None):
        """Sum ``vals`` into ``n`` bins. 2-D vals need ``idx`` sorted and ``counts``."""
        if vals.ndim == 1:
            return np.bincount(idx, weights=vals, minlength=n).astype(self.dtype, copy=False)
        out = np.zeros((n, vals.shape[1]), dtype=self.dtype)
        nz = counts > 0
        offsets = np.concatenate(([0], np.cumsum(counts)[:-1]))[nz]
        if len(offsets):
            out[nz] = np.add.reduceat(vals, offsets, axis=0)
        return out

    def segment_max(self, idx, vals, n, counts):
        """Max of ``vals`` per bin; ``idx`` must be sorted (it is, by construction)."""
        out = np.zeros(n, dtype=self.dtype)
        nz = counts > 0
        offsets = np.concatenate(([0], np.cumsum(counts)[:-1]))[nz]
        if len(offsets):
            out[nz] = np.maximum.reduceat(vals, offsets)
        return out

    def memory_peak_mb(self):
        return None

    def reset_memory_peak(self):
        pass


class TorchBackend:
    name = "torch"

    def __init__(self, device: str = "cuda", seed: int = 0, dtype: str = "float32"):
        import torch

        self.torch = torch
        self.xp = torch
        self.device = device
        self.dtype = getattr(torch, dtype)
        torch.manual_seed(seed)
        if device.startswith("cuda"):
            torch.cuda.manual_seed_all(seed)

    def asarray(self, x, dtype=None):
        t = self.torch
        if isinstance(x, t.Tensor):
            return x.to(self.device, dtype=dtype or self.dtype)
        return t.as_tensor(np.array(x), dtype=dtype or self.dtype, device=self.device)

    def asint(self, x):
        return self.torch.as_tensor(np.array(x), dtype=self.torch.int64, device=self.device)

    def to_numpy(self, a):
        return a.detach().cpu().numpy()

    def sync(self):
        if self.device.startswith("cuda"):
            self.torch.cuda.synchronize()

    def ndtr(self, a):
        return self.torch.special.ndtr(a)

    def zeros(self, shape):
        return self.torch.zeros(shape, dtype=self.dtype, device=self.device)

    def arange(self, n):
        return self.torch.arange(n, device=self.device)

    def cumsum(self, a):
        return self.torch.cumsum(a, 0)

    def sum(self, a, axis=None):
        return a.sum() if axis is None else a.sum(dim=axis)

    def poisson(self, lam, n):
        rate = self.torch.full((n,), float(lam), dtype=self.torch.float32, device=self.device)
        return self.torch.poisson(rate).long()

    def uniform(self, n):
        return self.torch.rand(n, dtype=self.dtype, device=self.device)

    def beta(self, a, b):
        # Beta(a, b) = Ga / (Ga + Gb). torch._standard_gamma runs on CPU and GPU.
        ga = self.torch._standard_gamma(a)
        gb = self.torch._standard_gamma(b)
        return self.torch.nan_to_num(ga / (ga + gb), nan=0.0)

    def searchsorted(self, sorted_a, v):
        return self.torch.searchsorted(sorted_a, v.to(sorted_a.dtype), right=True)

    def repeat(self, values, counts):
        return self.torch.repeat_interleave(values, counts)

    def segment_sum(self, idx, vals, n, counts=None):
        shape = (n,) if vals.ndim == 1 else (n, vals.shape[1])
        return self.torch.zeros(shape, dtype=vals.dtype, device=self.device).index_add_(0, idx, vals)

    def segment_max(self, idx, vals, n, counts):
        out = self.torch.zeros(n, dtype=vals.dtype, device=self.device)
        return out.scatter_reduce_(0, idx, vals, reduce="amax", include_self=True)

    def memory_peak_mb(self):
        if self.device.startswith("cuda"):
            return self.torch.cuda.max_memory_allocated() / 2**20
        return None

    def reset_memory_peak(self):
        if self.device.startswith("cuda"):
            self.torch.cuda.reset_peak_memory_stats()


def get_backend(name: str = "numpy", seed: int = 0, dtype: str = "float32"):
    """``name`` is one of: numpy, torch-cpu, torch-cuda (alias: cuda, gpu)."""
    name = name.lower()
    if name == "numpy":
        return NumpyBackend(seed=seed, dtype=dtype)
    if name in ("torch-cpu", "torch_cpu"):
        return TorchBackend("cpu", seed=seed, dtype=dtype)
    if name in ("torch-cuda", "torch_cuda", "cuda", "gpu"):
        return TorchBackend("cuda", seed=seed, dtype=dtype)
    raise ValueError(f"unknown backend {name!r}")


def available_backends():
    out = ["numpy"]
    try:
        import torch

        out.append("torch-cpu")
        if torch.cuda.is_available():
            out.append("torch-cuda")
    except ImportError:
        pass
    return out


class Timer:
    """Wall-clock timer that synchronises the device before reading the clock."""

    def __init__(self, be):
        self.be = be

    def __enter__(self):
        self.be.sync()
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        self.be.sync()
        self.seconds = time.perf_counter() - self.t0
