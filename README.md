# HaloTQ

**HaloTQ** is a low-bit LLM weight quantization format designed from the ground up for **AMD Strix Halo (`gfx1151`)** and RDNA 3.5 unified-memory GPUs.

> **Why another quantization format?**
> Strix Halo gives you 128+ GiB of unified memory and strong INT8/FP16 matrix compute, so you can run 100B+ MoE models locally — **but it has no hardware FP4/FP8 tensor cores**, and 32-bit integer multiplies run at quarter speed.
>
> Existing formats force an awkward tradeoff on this hardware:
> - **GGUF (`Q4_K_M`)** has fast prefill, but uses ~15–20% more memory and leaves decode speed on the table.
> - **EXL3** is compact and accurate, but its codebook math relies on 32-bit integer multiplies and two-sided transforms that slow down RDNA 3.5 load times and prefill.
>
> **HaloTQ** bridges that gap: trellis-grade accuracy and compact size, with decode and prefill speeds that match or beat GGUF on RDNA 3.5.

---

## How It Works (The Short Version)

HaloTQ is built around three simple ideas that fit together cleanly on RDNA 3.5:

```mermaid
flowchart LR
    A["Input Activations (x)"] --> B["WHT-128 Rotate + Int8 Quant"]
    W["Packed .htq Weights (2.5–5.0 bpw)"] --> C["24-bit Hash Trellis Decode (in registers, zero LDS)"]
    B --> D["RDNA 3.5 v_dot4 / INT8 WMMA"]
    C --> D
    D --> E["Multiply by Row Scale (s_row)"]
```

1. **Smooth outliers once (`WHT-128`):**
   Every 128-element input group is rotated with a fast Walsh-Hadamard Transform. That spreads weight outliers into a predictable Gaussian-like distribution, so a single fixed codebook works well across the whole model — and because we only rotate the *input* side, there is no extra transform on the output.
2. **Decode weights purely in registers (zero lookup tables):**
   Instead of reading large codebook tables from shared memory (which causes bank conflicts) or running slow 32-bit integer multiplies, HaloTQ uses a 16-bit trellis whose codebook is computed on the fly with **24-bit integer multiply-add** — a full-rate, single-cycle instruction on RDNA 3.5. It supports clean half-bit steps from **`2.5 bpw` to `5.0 bpw`** (`B2` 2-weights-per-step for MoE experts, `1D` 1-weight-per-step for sensitive attention layers).
3. **Store tiles in GPU-native order:**
   Decoded weights are signed 8-bit integers (`[-126, +126]`), so prefill feeds straight into RDNA 3.5's `16×16×16` `int8` WMMA instructions and single-token decode runs directly on `v_dot4` at ~93–100% of LPDDR5X memory bandwidth. Shards are laid out in contiguous `256×128` tile runs for fast loading and zero-repack disk streaming.

*(Note: HaloTQ is a **weight** quantization format, not a KV-cache compressor. The name comes from **Strix Halo** + **Transform Quantization**.)*

---

## First Model Result: Hy 4.1 Flash

Our first full-scale checkpoint — **`tencent/Hy4.1-flash`** (`4.0 bpw` MoE + `5.0 bpw` attention, `75.39 GiB` resident) — is already running in Gufo on Radeon 8060S (`gfx1151`):

- **Compact:** `15.5 GiB` smaller than `Q4_K_M` (`75.39 GiB` vs `90.91 GiB`), leaving ~39 GiB free on a 128 GiB machine for 1M context, vision, and speculative drafting.
- **Fastest across the board:** `12.2 s` load (`4×` faster than EXL3), `998 tok/s` prefill (`pp2048`), `25.4 tok/s` sampled AR decode (`+22.9%` over `Q4_K_M`), and `36.4–37.6 tok/s` with DFly 2.1 speculative decoding (`+5.0%` over EXL3 at default `T=0.9`).
- **Highest overall fidelity:** `#1` in 6-domain exact BF16 KL divergence (`0.2452` mean KL across 24,552 tokens — beating both `EXL3 4.0bpw` and `Q4_K_M`, with standout gains on coding and math).

See **[`benchmarks/hy4.1-flash.md`](benchmarks/hy4.1-flash.md)** for the complete methodology and head-to-head tables.

---

## Supported Bitrates

| Family | Modes | Bitrates | Best For |
|---|---|---|---|
| **`B2`** (2D vector trellis) | `B2_5`, `B2_6`, `B2_7`, `B2_8` | `2.5, 3.0, 3.5, 4.0 bpw` | MoE routed experts & bulk weights |
| **`1D`** (1D scalar trellis) | `1D_3`, `1D_4`, `1D_5` | `3.0, 4.0, 5.0 bpw` | Attention projections & dense MLPs |

---

## Repository Contents & Roadmap

- **[`SPEC.md`](SPEC.md)** — Complete binary layout, trellis math, hash constants, and `halotq.json` manifest specification (`halotq-v1`).
- **[`benchmarks/hy4.1-flash.md`](benchmarks/hy4.1-flash.md)** — Detailed Hy 4.1 Flash quality and speed benchmarks on Strix Halo (`gfx1151`).

**Coming next:**
- Standalone reference encoder/decoder (C++ & Python) with bit-exact test vectors
- Packaged CUDA & HIP quantizer CLI (`B2`/`1D` Act-Order GPTQ + routing-weighted MoE Hessians + `gamma_H` energy preservation)
- Optional post-hoc `+0 B` KL row-scale healing pass
- Recipes for `3.0–3.5 bpw` compact checkpoints and NVMe-streamed `DeepSeek V4.1 Flash`

## License

MIT — see [LICENSE](LICENSE).
