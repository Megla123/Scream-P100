"""oQ (MLX-style) affine dequantization, group_size=64 along the last dim.

Stage-1 checkpoint layout per quantized matrix (rows x cols):
  <name>.weight  U32 [rows, cols*bits/32]   packed codes, LSB-first per word
  <name>.scales  BF16 [rows, cols/64]
  <name>.biases  BF16 [rows, cols/64]
Dequant: x = code * scale + bias, per group of 64 columns.
bits is deduced from shapes unless given (4 or 8 in stage 1).

Stage-2 layout (our quantizer): identical scales/biases, but codes are a
U8 byte stream [rows, ceil(cols*bits/8)] packed LSB-first across bytes
(continuous bitstream per row). `dequant6` handles bits=6 (and 4/8) for it.
"""
import numpy as np

from safetensors_io import to_f32


def deduce_bits(packed_width, cols, group=64):
    n_groups = cols // group
    if cols % group:
        raise ValueError(f"cols {cols} not divisible by group {group}")
    bits = packed_width * 32 // cols
    if bits * cols != packed_width * 32 or bits not in (2, 3, 4, 5, 6, 8):
        raise ValueError(f"cannot deduce bits: width {packed_width} cols {cols}")
    return bits, n_groups


def unpack_u32(packed, cols, bits):
    """packed: uint32 [..., cols*bits/32] LSB-first -> codes [..., cols]."""
    per = 32 // bits
    shift = (np.arange(per, dtype=np.uint32) * np.uint32(bits))
    if packed.shape[-1] * per < cols:
        raise ValueError("packed too narrow")
    codes = (packed[..., :, None] >> shift) & np.uint32((1 << bits) - 1)
    return codes.reshape(*packed.shape[:-1], -1)[..., :cols]


def unpack_bytes(packed, cols, bits):
    """packed: uint8 [..., ceil(cols*bits/8)] LSB-first bitstream -> codes."""
    flat = packed.reshape(-1, packed.shape[-1]).astype(np.uint64)
    # expand bits: value j occupies bits [j*bits, (j+1)*bits) of the stream
    byte_idx = (np.arange(cols) * bits) // 8
    bit_off = ((np.arange(cols) * bits) % 8).astype(np.uint64)
    b0 = flat[:, byte_idx].astype(np.uint64)
    b1 = flat[:, np.minimum(byte_idx + 1, flat.shape[1] - 1)].astype(np.uint64)
    codes = ((b0 >> bit_off) | (b1 << (np.uint64(8) - bit_off))) & np.uint64((1 << bits) - 1)
    codes = np.where(bit_off == 0, b0 & np.uint64((1 << bits) - 1), codes)
    return codes.reshape(*packed.shape[:-1], cols)


def apply_affine(codes, scales, biases, group=64):
    """codes int [..., cols]; scales/biases f32 [..., cols/group]."""
    cols = codes.shape[-1]
    ng = cols // group
    c = codes.reshape(*codes.shape[:-1], ng, group).astype(np.float32)
    s = scales[..., :, None].astype(np.float32)
    b = biases[..., :, None].astype(np.float32)
    return (c * s + b).reshape(*codes.shape[:-1], cols)


def dequant_oq(weight_u32, scales_bf16, biases_bf16, group=64, bits=None):
    cols = scales_bf16.shape[-1] * group
    if bits is None:
        bits, _ = deduce_bits(weight_u32.shape[-1], cols, group)
    codes = unpack_u32(weight_u32, cols, bits)
    return apply_affine(codes, to_f32(scales_bf16), to_f32(biases_bf16), group)


def dequant_packed_bytes(weight_u8, scales_bf16, biases_bf16, group=64, bits=6):
    cols = scales_bf16.shape[-1] * group
    codes = unpack_bytes(weight_u8, cols, bits)
    return apply_affine(codes, to_f32(scales_bf16), to_f32(biases_bf16), group)


def pack_bytes(values_f32, bits, group=64):
    """Affine-quantize rows (last dim multiple of group) -> (u8 codes packed,
    scales bf16-bits uint16, biases bf16-bits uint16). Inverse of the above."""
    cols = values_f32.shape[-1]
    ng = cols // group
    v = values_f32.reshape(*values_f32.shape[:-1], ng, group)
    lo = v.min(axis=-1)
    hi = v.max(axis=-1)
    qmax = float((1 << bits) - 1)
    scale = np.where(hi > lo, (hi - lo) / qmax, 1.0)
    codes = np.round((v - lo[..., None]) / scale[..., None])
    codes = np.clip(codes, 0, qmax).astype(np.uint8).reshape(*values_f32.shape[:-1], cols)
    # pack LSB-first per row (chunked packbits, bitorder='little' == stream)
    rows = codes.reshape(-1, cols)
    nbytes = (cols * bits + 7) // 8
    out = np.empty((rows.shape[0], nbytes), dtype=np.uint8)
    shifts = np.arange(bits, dtype=np.uint64)
    CH = 8192
    for s in range(0, rows.shape[0], CH):
        chunk = rows[s:s + CH]
        bitarr = ((chunk[..., None] >> shifts) & 1).astype(np.uint8).reshape(chunk.shape[0], -1)
        if bitarr.shape[1] < nbytes * 8:
            bitarr = np.pad(bitarr, ((0, 0), (0, nbytes * 8 - bitarr.shape[1])))
        out[s:s + CH] = np.packbits(bitarr, axis=1, bitorder="little")
    def to_bf16(x):
        return (x.view(np.float32).view(np.uint32) >> 16).astype("<u2")
    return (out.reshape(*values_f32.shape[:-1], -1),
            to_bf16(scale.astype(np.float32)), to_bf16(lo.astype(np.float32)))
