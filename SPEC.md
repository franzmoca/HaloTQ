# HaloTQ Format Specification (`halotq-v1`)

This document specifies the mathematical definition, binary tile layout, and manifest schema for **HaloTQ** (`.htq` weight shards + `halotq.json`).

---

## 1. Supported Quantization Modes

HaloTQ quantizes a weight matrix `W` of shape `[out, in]` (where `out % 256 == 0` and `in % 128 == 0`) along the input dimension after applying a block-diagonal 128-point Walsh-Hadamard Transform (`H_128`).

Each HaloTQ tensor uses one of 7 valid `(V, step_bits)` modes:

| Mode | `V` (weights / step) | `step_bits` | Effective Weight Rate | Bytes / Col / 16-Row Tile (`B`) | Typical Use |
|---|---:|---:|---:|---:|---|
| `B2_5` | `2` | `5` | `2.50 bpw` | `5` | Ultra-compact MoE experts |
| `B2_6` | `2` | `6` | `3.00 bpw` | `6` | Compact MoE experts |
| `B2_7` | `2` | `7` | `3.50 bpw` | `7` | Balanced MoE experts |
| `B2_8` | `2` | `8` | `4.00 bpw` | `8` | High-quality MoE experts |
| `1D_3` | `1` | `3` | `3.00 bpw` | `6` | Compact dense projections |
| `1D_4` | `1` | `4` | `4.00 bpw` | `8` | Balanced dense projections |
| `1D_5` | `1` | `5` | `5.00 bpw` | `10` | High-precision attention / dense |

Bytes per column per 16-row tile:

```text
B(V, step_bits) = 2 * step_bits   if V == 1
                = step_bits       if V == 2
```

---

## 2. Input Transform (`WHT-128`)

Every 128-element input block `x` is transformed in-place by the normalized Sylvester Walsh-Hadamard Transform:

```text
x_rot = (1 / sqrt(128)) * H_128 * x
inv_sqrt_128 = 0.08838834764831845f
```

Because `H_128 / sqrt(128)` is symmetric and orthogonal (`H_128^T * H_128 = 128 * I`), the linear product is preserved:

```text
W * x = (W * H_128 / sqrt(128)) * (H_128 / sqrt(128) * x) = W_rot * x_rot
```

Quantization is performed on `W_rot` (1-sided rotation). At inference time, activations are rotated once via `WHT-128` (and optionally quantized to symmetric per-group `int8` for `v_dot4` / `iu8` WMMA); no inverse Hadamard transform is required on outputs.

---

## 3. Computed-Hash 16-Bit Tail-Biting Trellis Codebook

Each column `j` of a 256-row run (`16` tiles of `16` rows each) is encoded as a **16-bit tail-biting shift-register trellis** (`state` in `[0, 65535]`):

- Tile `t` (`0..15` within its 256-row run) initializes its starting 16-bit state `s` from the low 16 bits of the previous tile `prev = (t - 1) & 15` in the same run (wrapping from tile `15` to tile `0`, hence *tail-biting*).
- Each 16-row tile executes `steps = 16 / V` transitions (`16` steps for `V = 1`, `8` steps for `V = 2`).
- At step `st_i` (`0 .. steps - 1`), a `step_bits`-wide symbol `sym` is extracted MSB-first at bit offset `bit = (steps - 1 - st_i) * step_bits` and shifted into the 16-bit state:

```cpp
s = ((s << step_bits) | sym) & 0xFFFFU;
```

- Each state `s` maps directly to `1` (`V = 1`) or `2` (`V = 2`) signed `int8` codebook integers in `[-126, +126]` via a 4-byte Irwin-Hall Gaussian hash using **24-bit multipliers** (compiling to full-rate `v_mad_u32_u24` on RDNA 3.5):

```cpp
constexpr uint32_t kA0 = 0xB5297BU;
constexpr uint32_t kB0 = 0x2545F491U;
constexpr uint32_t kA1 = 0xF5A8B3U;
constexpr uint32_t kB1 = 0xE635B171U;

inline int8_t CodebookQ(uint32_t state, uint32_t a, uint32_t b) {
  const uint32_t h = (state * a + b) & 0x3F3F3F3FU;
  return static_cast<int8_t>(
      int((h & 63U) + ((h >> 8) & 63U) + ((h >> 16) & 63U) + ((h >> 24) & 63U)) - 126);
}
```

- For `V = 1`: row `t * 16 + st_i` gets `CodebookQ(s, kA0, kB0)`.
- For `V = 2`: row `t * 16 + st_i * 2` gets `CodebookQ(s, kA0, kB0)`, and row `t * 16 + st_i * 2 + 1` gets `CodebookQ(s, kA1, kB1)`.

Dequantized rotated weights are reconstructed as:

```text
W_rot_hat[r, j] = s_row[r] * Q[r, j]     (Q[r, j] in [-126, +126])
```

where `s_row` is stored as one `float16` (or `float32`, per manifest) scale per output row (and per expert for 3D MoE tensors).

---

## 4. Binary Memory Layout (Run-Group-Contiguous Planar Tiles)

To maximize coalesced 128-bit wave32 loads on `gfx1151` without shared-memory staging, codes are stored in **run-group-contiguous planar order**:

```text
[expert : 0 .. E - 1]
  [run  : 0 .. (out / 256) - 1]       // 256 output rows = 16 tiles of 16 rows
    [g  : 0 .. (in / 128) - 1]        // 128-column WHT group
      [tin : 0 .. 15]                 // tile index within run
        [plane_u16 : 0 .. (B / 2) - 1]// 128 x uint16_t (256 bytes, little-endian)
        [plane_u8  : if (B & 1)]      // 128 x uint8_t  (128 bytes)
```

Total `uint32_t` code words and bytes per matrix (`out x in`):

```text
code_words = (out / 256) * in * 4 * B
code_bytes = 4 * code_words = (out * in * B) / 16
```

`code_bytes` equals the exact bit-packed weight size with **zero padding overhead**.

---

## 5. Container & Manifest Format (`.htq` + `halotq.json`)

A HaloTQ checkpoint directory contains:
- **`halotq.json`** — JSON manifest with format metadata, integrity hashes, and tensor byte ranges
- **`trunk.htq` + `layer_00.htq .. layer_NN.htq`** — Raw binary weight shards (each tensor aligned to 64-byte boundaries)

### Manifest Top-Level Fields

```json
{
  "format": "halotq-v1",
  "quantizer_version": "halotq-v3.0",
  "recipe_sha256": "<sha256 of quantization recipe + corpus>",
  "weights_sha256": "<sha256 across all shard sha256s>",
  "config_gguf": "/path/to/config-shard.gguf",
  "engram_gguf": "/path/to/engram-shard.gguf",
  "shards": {
    "layer_01.htq": { "bytes": 1931505024, "sha256": "..." }
  },
  "tensors": {}
}
```

### Tensor Entry Types

1. **`"kind": "halotq"`** (quantized 2D dense or 3D MoE tensor):

```json
{
  "shard": "layer_01.htq",
  "kind": "halotq",
  "v": 2,
  "step_bits": 8,
  "dims": [512, 1536, 1536],
  "codes_offset": 123456,
  "codes_bytes": 603979776,
  "scales_offset": 604103232,
  "scales_bytes": 1572864,
  "scales_dtype": "f16"
}
```

2. **`"kind": "raw"`** (unquantized or GGML-packed trunk tensors such as norms, routers, `Q8_0` embeddings/projections, `BF16` LM head):

```json
{
  "shard": "layer_01.htq",
  "kind": "raw",
  "ggml_type": 8,
  "dims": [3072, 1024],
  "offset": 12416,
  "bytes": 3342336
}
```

---

## 6. Reference Quantization Recipe (`halotq-v3.0`)

The v3 quantizer targets optimal fidelity within the exact same `halotq-v1` wire format (`+0 B` storage overhead):

1. **Single-document calibration** (zero cross-document seams in calibration sequences).
2. **Exact FP64 Act-Order GPTQ** via reverse Cholesky + LAPACK `dtrtri` (with strict `0/0` fallback verification).
3. **Routing-weight-aware MoE Hessians**:
   ```text
   H_e = sum_t(w[t, e]^2 * x_t * x_t^T) / sum_t(w[t, e]^2)
   ```
   with Kish effective-sample-size shrinkage toward the global layer Hessian for low-hit experts.
4. **16-bit tail-biting Viterbi encoding** with `sim_a8` activation-quantization-aware scale calibration.
5. **Closed-form H-weighted per-row scale polish + `gamma_H` output-energy preservation**:
   ```text
   gamma_H = clamp(sqrt(tr(W * H * W^T) / tr(W_hat * H * W_hat^T)), 1.0, 1.5)
   ```
   folded directly into `s_row` (`+0 B` storage, `+0` runtime cost).
