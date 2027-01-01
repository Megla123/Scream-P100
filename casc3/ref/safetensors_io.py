"""Minimal safetensors reader (mmap, numpy only) for Cascade-3 checkpoints.

Supports the dtypes used by the stage-1 (oQ4e-MTP, MLX-style) and stage-2
(our quantizer) trees: BF16, F16, F32, U32, U8, I64/I32 (tokenizer-free).
No torch required.
"""
import json
import mmap
import struct
from pathlib import Path

import numpy as np

_DTYPES = {
    "BF16": np.dtype("<u2"),
    "F16": np.dtype("<f2"),
    "F32": np.dtype("<f4"),
    "F64": np.dtype("<f8"),
    "U8": np.dtype(np.uint8),
    "U32": np.dtype("<u4"),
    "I32": np.dtype("<i4"),
    "I64": np.dtype("<i8"),
    "BOOL": np.dtype(np.bool_),
}


def bf16_to_f32(a):
    return (a.astype(np.uint32) << np.uint32(16)).view(np.float32)


def to_f32(a):
    a = np.asarray(a)
    if a.dtype == np.dtype("<u2"):  # BF16 stored as bits
        return bf16_to_f32(a)
    if a.dtype == np.dtype("<f2"):
        return a.astype(np.float32)
    return a.astype(np.float32, copy=False)


class Shard:
    def __init__(self, path):
        self.path = Path(path)
        self._f = open(self.path, "rb")
        self._mm = mmap.mmap(self._f.fileno(), 0, access=mmap.ACCESS_READ)
        (hlen,) = struct.unpack_from("<Q", self._mm, 0)
        self.header = json.loads(self._mm[8:8 + hlen])
        self.base = 8 + hlen
        self.metadata = self.header.pop("__metadata__", {})

    def names(self):
        return list(self.header.keys())

    def raw(self, name):
        """Array view with storage dtype (BF16 as uint16 bits)."""
        t = self.header[name]
        dt = _DTYPES[t["dtype"]]
        lo, hi = t["data_offsets"]
        arr = np.frombuffer(self._mm, dtype=dt, count=(hi - lo) // dt.itemsize,
                            offset=self.base + lo)
        return arr.reshape(t["shape"]) if t["shape"] else arr.reshape(())

    def f32(self, name):
        return to_f32(self.raw(name))

    def close(self):
        self._mm.close()
        self._f.close()


class Checkpoint:
    """A sharded safetensors checkpoint directory (index json optional)."""

    def __init__(self, root):
        self.root = Path(root)
        idx = self.root / "model.safetensors.index.json"
        self.weight_map = {}
        if idx.exists():
            self.weight_map = json.loads(idx.read_text())["weight_map"]
        self._shards = {}

    def shard_for(self, name):
        if name in self.weight_map:
            fname = self.weight_map[name]
        else:
            fname = None
            for p in sorted(self.root.glob("*.safetensors")):
                s = self.shard(p.name)
                if name in s.header:
                    fname = p.name
                    break
            if fname is None:
                raise KeyError(name)
        return self.shard(fname)

    def shard(self, fname):
        if fname not in self._shards:
            self._shards[fname] = Shard(self.root / fname)
        return self._shards[fname]

    def names(self):
        if self.weight_map:
            return sorted(self.weight_map.keys())
        out = []
        for p in sorted(self.root.glob("*.safetensors")):
            out += self.shard(p.name).names()
        return out

    def raw(self, name):
        return self.shard_for(name).raw(name)

    def f32(self, name):
        return self.shard_for(name).f32(name)

    def header_entry(self, name):
        return self.shard_for(name).header[name]

    def close(self):
        for s in self._shards.values():
            s.close()
