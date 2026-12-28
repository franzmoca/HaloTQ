"""Checks halotq.py against digests made with the runtime's own C++ decoder. Run: python3 test_halotq.py"""
import hashlib

import numpy as np

import halotq

OUT, IN = 512, 384
# (V, step_bits) -> SHA-256 of the decoded int8 matrix, row by row.
DIGESTS = {
    (1, 3): "625a09ed9f0fab7ff1ff0cb9fe99544e50955a51cf3767f5eaeaf8cfb9d02bc6",
    (1, 4): "e0e2a4910c719d32472d764024641b62749aa4e1bc193246d7ac6c4b1fc42beb",
    (1, 5): "e3ed17d8405f5efc904c8e34a4443bc495e85eb03ab28803dc52e0e9cb1a9d4b",
    (2, 5): "19571bbc63012bd5aa4f678d05b1fbe3ff661f1ae42d9861d6cfe6a95d17c4f8",
    (2, 6): "0582bac5555004805f0211c8e234548dafb4e39b1d59faf6c7f20bec58fda4c6",
    (2, 7): "3d7af8025b27e3470c8892e46639dc5f972bdae97772692ef37394201f0ba12f",
    (2, 8): "a3a87b54dbd3329b60aad80331d61265722d295b54815b5c47bfe013801070b2",
}


def test_codes(v, step_bits):
    """Pseudo-random code words: x = x * 1664525 + 1013904223 mod 2^32, starting from 1, little-endian."""
    x, words = 1, []
    for _ in range(OUT * IN * halotq.bytes_per_column(v, step_bits) // 64):
        x = (x * 1664525 + 1013904223) & 0xFFFFFFFF
        words.append(x)
    return np.array(words, "<u4").tobytes()


def main():
    assert set(DIGESTS) == halotq.MODES
    for (v, step_bits), digest in DIGESTS.items():
        q = halotq.decode_codes(test_codes(v, step_bits), OUT, IN, v, step_bits)
        assert hashlib.sha256(q.tobytes()).hexdigest() == digest, (v, step_bits)
    x = np.random.default_rng(0).standard_normal((3, 256), np.float32)
    assert np.allclose(halotq.wht128(halotq.wht128(x)), x, atol=1e-5)
    hadamard = np.array([[(-1) ** bin(i & j).count("1") for j in range(128)] for i in range(128)]) / np.sqrt(128)
    assert np.allclose(halotq.wht128(x[:, :128]), x[:, :128] @ hadamard, atol=1e-5)
    print(f"{len(DIGESTS)} modes and the transform: ok")


if __name__ == "__main__":
    main()
