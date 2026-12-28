"""Reference reader for HaloTQ checkpoints (halotq-v1), in plain NumPy.

It follows SPEC.md step by step and favours clarity over speed: use it to check another implementation, not to run
a model.

    python3 halotq.py CHECKPOINT                    # list the tensors
    python3 halotq.py CHECKPOINT TENSOR [EXPERT]    # decode one matrix and print a summary
"""
import json
import pathlib
import sys

import numpy as np

A0, B0 = 0xB5297B, 0x2545F491
A1, B1 = 0xF5A8B3, 0xE635B171
RUN, TILE, GROUP = 256, 16, 128
MODES = {(1, 3), (1, 4), (1, 5), (2, 5), (2, 6), (2, 7), (2, 8)}


def codebook(state, a, b):
    """The int8 value of each 16-bit trellis state (SPEC section 3)."""
    h = (state.astype(np.uint64) * a + b) & 0x3F3F3F3F
    return (sum((h >> shift) & 63 for shift in (0, 8, 16, 24)).astype(np.int64) - 126).astype(np.int8)


def bytes_per_column(v, step_bits):
    """Bytes one column of a 16-row tile takes."""
    return 2 * step_bits if v == 1 else step_bits


def decode_codes(codes, out, in_, v, step_bits):
    """Codes of one matrix -> int8 array [out, in] of codebook values."""
    if (v, step_bits) not in MODES or out % RUN or in_ % GROUP:
        raise ValueError("not a valid HaloTQ matrix")
    b = bytes_per_column(v, step_bits)
    tiles = np.frombuffer(codes, np.uint8).reshape(out // RUN, in_ // GROUP, RUN // TILE, GROUP * b)

    # Bytes of every column in significance order: the u16 planes, then the u8 plane when b is odd (section 4).
    n16 = b // 2
    planes = tiles[..., :n16 * 2 * GROUP].reshape(*tiles.shape[:3], n16, GROUP, 2)
    columns = np.moveaxis(planes, 3, 4).reshape(*tiles.shape[:3], GROUP, 2 * n16)
    if b & 1:
        columns = np.concatenate([columns, tiles[..., n16 * 2 * GROUP:, None]], axis=-1)

    # Each tile starts from the low 16 bits of the tile before it, and tile 0 from tile 15 (section 3).
    low16 = columns[..., 0].astype(np.uint32) | columns[..., 1].astype(np.uint32) << 8
    state = np.roll(low16, 1, axis=2)

    bits = np.unpackbits(columns, axis=-1, bitorder="little")
    steps = TILE // v
    rows = np.empty((*tiles.shape[:3], TILE, GROUP), np.int8)
    for step in range(steps):
        first = (steps - 1 - step) * step_bits
        symbol = sum(bits[..., first + k].astype(np.uint32) << k for k in range(step_bits))
        state = (state << step_bits | symbol) & 0xFFFF
        rows[..., step * v, :] = codebook(state, A0, B0)
        if v == 2:
            rows[..., step * v + 1, :] = codebook(state, A1, B1)
    # [run, group, tile, row, column] -> [out, in]
    return rows.transpose(0, 2, 3, 1, 4).reshape(out, in_)


def wht128(x):
    """Orthonormal Walsh-Hadamard transform of every 128 values along the last axis (section 2)."""
    y = np.array(x, np.float32).reshape(-1, GROUP)
    h = 1
    while h < GROUP:
        y = y.reshape(-1, GROUP // (2 * h), 2, h)
        y = np.stack([y[:, :, 0] + y[:, :, 1], y[:, :, 0] - y[:, :, 1]], axis=2).reshape(-1, GROUP)
        h *= 2
    return (y / np.sqrt(np.float32(GROUP))).reshape(np.shape(x))


class Checkpoint:
    def __init__(self, directory):
        self.dir = pathlib.Path(directory)
        self.manifest = json.loads((self.dir / "halotq.json").read_text())
        if self.manifest["format"] != "halotq-v1":
            raise ValueError("unsupported format " + self.manifest["format"])
        self.tensors = self.manifest["tensors"]

    def _read(self, shard, offset, count):
        with open(self.dir / shard, "rb") as f:
            f.seek(offset)
            return f.read(count)

    def rotated(self, name, expert=0):
        """Codebook values [out, in] and row scales [out] of one matrix."""
        t = self.tensors[name]
        if t["kind"] != "halotq":
            raise ValueError(f"{name} is stored as raw ggml type {t['ggml_type']}")
        if not 0 <= expert < t["experts"]:
            raise IndexError(f"{name} has {t['experts']} matrices")
        size, scales = t["codes_bytes"] // t["experts"], 4 * t["out"]
        codes = self._read(t["shard"], t["codes_offset"] + expert * size, size)
        s = np.frombuffer(self._read(t["shard"], t["scales_offset"] + expert * scales, scales), "<f4")
        return decode_codes(codes, t["out"], t["in"], t["v"], t["step_bits"]), s

    def weight(self, name, expert=0):
        """The matrix [out, in] in its original basis: the approximation of the unquantized weight."""
        q, s = self.rotated(name, expert)
        return wht128(q * s[:, None])


def main(argv):
    if len(argv) < 2:
        raise SystemExit(__doc__)
    ckpt = Checkpoint(argv[1])
    if len(argv) == 2:
        for name, t in ckpt.tensors.items():
            if t["kind"] == "halotq":
                rate = t["step_bits"] / t["v"]
                print(f"{name}: {t['experts']} x [{t['out']}, {t['in']}], {rate} bpw")
            else:
                print(f"{name}: raw ggml type {t['ggml_type']} {t['dims']}")
        return
    w = ckpt.weight(argv[2], int(argv[3]) if len(argv) > 3 else 0)
    print(f"{argv[2]}: shape {w.shape}, rms {np.sqrt((w ** 2).mean()):.6g}")
    print(w[:4, :6])


if __name__ == "__main__":
    main(sys.argv)
