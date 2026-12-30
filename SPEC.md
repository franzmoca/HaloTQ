# HaloTQ format (`halotq-v1`)

A HaloTQ checkpoint is a directory with a manifest, `halotq.json`, and binary shards, `*.htq`. This document says how
to turn them back into weights. [`reference/halotq.py`](reference/halotq.py) follows it section by section.

All integers and floats are little-endian. `[out, in]` is a matrix with `out` rows and `in` columns, as in
`y = W x`.

## 1. Modes

A mode is a pair `(V, step_bits)`: each trellis step reads `step_bits` bits and produces `V` weights.

| Mode | `V` | `step_bits` | Bits per weight | `B` |
|---|---:|---:|---:|---:|
| `B2_5` | 2 | 5 | 2.5 | 5 |
| `B2_6` | 2 | 6 | 3.0 | 6 |
| `B2_7` | 2 | 7 | 3.5 | 7 |
| `B2_8` | 2 | 8 | 4.0 | 8 |
| `1D_3` | 1 | 3 | 3.0 | 6 |
| `1D_4` | 1 | 4 | 4.0 | 8 |
| `1D_5` | 1 | 5 | 5.0 | 10 |

`B = 16 * step_bits / (8 * V)` is the number of bytes for 16 weights of one column. No other pair is valid. `out` must
be a multiple of 256 and `in` a multiple of 128.

The bit rate leaves out the row scales, which add `32 / in` bits per weight: 0.02 for `in = 1536`.

## 2. Transform

Weights are stored rotated on the input side. `H` is the 128 × 128 Sylvester Hadamard matrix divided by `sqrt(128)`:

```text
H[i][j] = (-1)^popcount(i & j) / sqrt(128)
```

`H` is symmetric and its own inverse. It applies to every block of 128 consecutive inputs, for weights and
activations alike:

```text
W_rot = W H        x_rot = H x        W x = W_rot x_rot
```

So a runtime rotates the activations once and leaves the outputs alone. To recover `W`, apply `H` to each block of
128 values in every row of `W_rot`.

## 3. Codes to weights

Each column is coded on its own, in **runs** of 256 rows. A run has 16 **tiles** of 16 rows, and each tile holds one
`8 * B`-bit integer per column, `code`.

**State.** Decoding keeps a 16-bit state `s`. A tile starts from the low 16 bits of the `code` of the tile before
it, in the same column and run. Tile 0 starts from tile 15. Every tile can therefore be decoded on its own.

**Steps.** A tile takes `16 / V` steps. Step `i` reads its symbol from the top of `code` downwards:

```text
steps  = 16 / V
symbol = (code >> ((steps - 1 - i) * step_bits)) & (2^step_bits - 1)
s      = ((s << step_bits) | symbol) & 0xFFFF
```

Three steps of a `V = 1`, 4-bit mode:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/trellis-dark.svg">
  <img src="assets/trellis-light.svg" alt="Three decoding steps. Each shifts four new bits into a 16-bit state, and the state is turned into a weight.">
</picture>

**Values.** The new state gives `V` integers from -126 to 126:

```c
int8_t value(uint32_t s, uint32_t a, uint32_t b) {
  uint32_t h = (s * a + b) & 0x3F3F3F3F;  // modulo 2^32
  return (h & 63) + (h >> 8 & 63) + (h >> 16 & 63) + (h >> 24 & 63) - 126;
}
```

| | `a` | `b` | Row in the tile |
|---|---|---|---|
| First value | `0xB5297B` | `0x2545F491` | `i * V` |
| Second value, `V = 2` only | `0xF5A8B3` | `0xE635B171` | `i * V + 1` |

`s` has 16 bits and `a` 24, so a 24-bit multiply-add gives the same result.

**Weights.** Each row has one scale:

```text
W_rot[r][j] = scale[r] * value[r][j]
```

## 4. Layout of the codes

The codes of a matrix are nested in this order, outermost first:

```text
expert             0 .. experts - 1
  run              0 .. out / 256 - 1      256 rows
    group          0 .. in / 128 - 1       128 columns
      tile         0 .. 15                 16 rows
        planes                             128 * B bytes
```

A tile's 128 columns are split into planes, starting from the least significant bits:

- `B / 2` planes (rounded down) of 128 `uint16`. Plane `p` holds bits `16p` to `16p + 15` of each column's `code`.
- If `B` is odd, one last plane of 128 `uint8` with the top 8 bits.

There is no padding:

```text
codes_bytes  = experts * out * in * B / 16
scales_bytes = experts * out * 4
```

Scales are `float32`, `[experts][out]`.

## 5. Manifest

```json
{
  "format": "halotq-v1",
  "quantizer_version": "halotq-v3.0",
  "weights_sha256": "96e6f7a6...",
  "recipe": {},
  "shards": {
    "layer_00.htq": { "bytes": 188886400, "sha256": "08ef37c3..." }
  },
  "tensors": {}
}
```

| Field | Required | Meaning |
|---|---|---|
| `format` | yes | `halotq-v1` |
| `tensors` | yes | One entry per tensor, below |
| `shards` | no | Size and SHA-256 of each shard. A reader must reject a shard of another size |
| `quantizer_version`, `recipe`, `recipe_sha256`, `weights_sha256` | no | How the checkpoint was made. Not needed to read it |

**A quantized tensor.** `experts` is 1 for a plain matrix.

```json
"blk.0.attn_q_b.weight": {
  "shard": "layer_00.htq", "kind": "halotq",
  "v": 1, "step_bits": 5,
  "experts": 1, "out": 8192, "in": 1024,
  "codes_offset": 167869824, "codes_bytes": 5242880,
  "scales_offset": 173112704, "scales_bytes": 32768
}
```

**Any other tensor** is stored as in a GGUF file: `ggml_type` is GGML's type number, and `dims` is in GGML's order, with
the row length first.

```json
"blk.0.attn_q_a.weight": {
  "shard": "layer_00.htq", "kind": "raw",
  "ggml_type": 8, "dims": [3072, 1024],
  "offset": 12416, "bytes": 3342336
}
```

Offsets count from the start of the shard. They must be multiples of 4, ranges must not overlap, and byte counts must
match the formulas above. The quantizer aligns every range to 64 bytes.

Tensor names are those of the model's GGUF.

## 6. Hy4.1 Flash

A Hy4.1 Flash checkpoint also has the original `config.json` and `tokenizer.json`, and two things for its Engram, a
lookup table that stays on disk:

- **`engram_gguf`**, a manifest field: the path of the GGUF file with `per_layer_token_embd.weight`. A relative path
  starts at the checkpoint directory.
- **`engram_index.safetensors`**: the hash multipliers, head sizes and token map that locate rows in that table, under
  the original checkpoint's tensor names.
