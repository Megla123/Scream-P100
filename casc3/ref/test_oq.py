"""Standalone tests: python3 -I casc3/ref/test_oq.py (from worktree root)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402

from oq import pack_bytes, dequant_packed_bytes, dequant_oq, unpack_u32  # noqa: E402
from safetensors_io import bf16_to_f32  # noqa: E402


def pack_u32(codes, bits):
    per = 32 // bits
    rows, cols = codes.shape
    pad = (-cols) % per
    c = np.pad(codes, ((0, 0), (0, pad))).astype(np.uint32)
    w = c.reshape(rows, cols // per + pad // per, per)
    shifts = (np.arange(per, dtype=np.uint32) * np.uint32(bits))
    return (w << shifts).sum(axis=-1).astype("<u4")


def f32_to_bf16(x):
    return (x.astype(np.float32).view(np.uint32) >> np.uint32(16)).astype("<u2")


def main():
    rng = np.random.default_rng(1)
    # bf16 conversion: odd last-dim must not pair-split
    x = rng.standard_normal((3, 5)).astype(np.float32)
    y = bf16_to_f32(f32_to_bf16(x))
    assert y.shape == x.shape and np.abs(y - x).max() < 0.01, (y, x)
    # byte-packed round trips (stage-2 format)
    for bits in (6, 4, 8):
        x = (rng.standard_normal((37, 2688)) * 0.02).astype(np.float32)
        p, s, b = pack_bytes(x, bits=bits)
        y = dequant_packed_bytes(p, s, b, bits=bits)
        rmse = float(np.sqrt(((x - y) ** 2).mean()))
        assert rmse < 0.12 * float(x.std()), (bits, rmse)
    # u32 packed round trips (stage-1 format), 4 and 8 bit
    for bits in (4, 8):
        x = (rng.standard_normal((41, 2688)) * 0.02).astype(np.float32)
        ng = 2688 // 64
        v = x.reshape(41, ng, 64)
        lo, hi = v.min(-1), v.max(-1)
        scale = (hi - lo) / ((1 << bits) - 1)
        codes = np.clip(np.round((v - lo[..., None]) / scale[..., None]), 0, (1 << bits) - 1)
        codes = codes.reshape(41, 2688).astype(np.uint32)
        packed = pack_u32(codes, bits)
        back = unpack_u32(packed, 2688, bits)
        assert np.array_equal(back, codes), bits
        y = dequant_oq(packed, f32_to_bf16(scale), f32_to_bf16(lo))
        rmse = float(np.sqrt(((x - y) ** 2).mean()))
        assert rmse < 0.15 * float(x.std()), (bits, rmse)
    print("test_oq OK")


if __name__ == "__main__":
    main()
