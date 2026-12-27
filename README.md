# HaloTQ

**HaloTQ** (**Strix Halo Transform Quantization**) is a hardware-co-designed low-bit LLM **weight quantization format** built specifically for **AMD RDNA 3.5 / Strix Halo (`gfx1151`, Radeon 8060S)** and unified-memory GPUs without native FP4/FP8 tensor cores.

HaloTQ combines:
- **1-sided 128-point Walsh-Hadamard Transform (`WHT-128`)** on activations/weights (applied once per input group, zero output rotation overhead)
- **Zero-LDS computed-hash 16-bit tail-biting trellis** (`B2` 2D vector trellis at `2.5–4.0 bpw` + `1D` scalar trellis at `3.0–5.0 bpw`) decoded with single-cycle 24-bit integer multiply-add (`v_mad_u32_u24`) directly into signed `int8`
- **Run-group-contiguous planar tile layout** (`256×128` runs of `16×128` tiles) engineered for `128-bit` coalesced wave32 decode (`v_dot4`) and `16×16×16` `iu8` WMMA prefill (`0x4B400000` bias trick)
- **Exact FP64 Act-Order GPTQ + routing-weight-aware MoE Hessians (`p=2`) + `sim_a8` + FITQ-style `gamma_H` output-energy row-scale preservation** (`+0 B` storage overhead)

---

## Headline Results — `tencent/Hy4.1-flash` on AMD Strix Halo (`gfx1151`)

Evaluated head-to-head on an idle AMD Radeon 8060S (`gfx1151`, 40 CUs, 256-bit LPDDR5X-8000, ~238 GB/s DRAM peak) using the same `gufo` runtime binary (`0` kernel spills):

### Throughput & Footprint (`gufo bench` + 6-Prompt Live `gufo serve` with DFly 2.1)

| Metric | `Q4_K_M` (GGUF) | `EXL3 4.0bpw` | **HaloTQ v3 (`B2_8` MoE + `1D_5` Attn)** | HaloTQ v3 vs EXL3 | HaloTQ v3 vs Q4_K_M |
|---|---:|---:|---:|---:|---:|
| **Resident GPU RAM** ↓ | `90.91 GiB` | `74.86 GiB` | **`75.39 GiB`** | `+0.53 GiB` | **`-15.52 GiB`** |
| **Model Load Time** ↓ | `17.5 s` | `49.2 s` | **`12.2 s`** | **`4.03×` faster** | **`1.43×` faster** |
| **Prefill `pp64`** ↑ | `289.92 tok/s` | `297.85 tok/s` | **`348.92 tok/s`** | **`+17.1%`** | **`+20.4%`** |
| **Prefill `pp256`** ↑ | `638.09 tok/s` | `609.29 tok/s` | **`721.56 tok/s`** | **`+18.4%`** | **`+13.1%`** |
| **Prefill `pp512`** ↑ | `795.30 tok/s` | `766.21 tok/s` | **`872.35 tok/s`** | **`+13.9%`** | **`+9.7%`** |
| **Prefill `pp2048`** ↑ | `990.38 tok/s` | `905.17 tok/s` | **`997.85 tok/s`** | **`+10.2%`** | **`+0.75%`** |
| **Sampled AR (`T=0.7, k=40, p=0.9`)** ↑ | `20.66 tok/s` | `24.10 tok/s` | **`25.39 tok/s`** | **`+5.4%`** | **`+22.9%`** |
| **DFly 2.1 Greedy (`T=0`, 6 prompts)** ↑ | — | `37.20 tok/s` | **`37.62 tok/s`** | **`+1.1%`** | — |
| **DFly 2.1 `T=0.7, k=40, p=0.9` (6 prompts)** ↑ | — | `36.53 tok/s` | **`36.77 tok/s`** | **`+0.7%`** | — |
| **DFly 2.1 Default (`T=0.9`, 6 prompts)** ↑ | — | `34.69 tok/s` | **`36.42 tok/s`** | **`+5.0%`** | — |

### Quality — 6-Domain Exact BF16 KL Divergence (`24,552` tokens)

All checkpoints scored identically via `hy4_eval_probe` against exact BF16 logits from `tencent/Hy4.1-flash` (`4,092` tokens/domain, same disk-backed FP8 Engram shard):

| Domain | **HaloTQ v3** (`75.3 GiB`) | `Q4_K_M` (`90.9 GiB`) | `EXL3 4.0bpw` (`74.9 GiB`) | HaloTQ v3 vs EXL3 |
|---|---:|---:|---:|---:|
| **`code`** | **`0.46053`** (`83.33%` top1) | `0.49877` (`82.65%`) | `0.50587` (`83.09%`) | **`-9.0%` KL** |
| **`math_think`** | **`0.22757`** (`89.17%` top1) | `0.23991` (`89.57%`) | `0.26715` (`89.10%`) | **`-14.8%` KL** |
| **`chat_tools`** | `0.30346` (`88.66%` top1) | `0.31357` (`88.76%`) | **`0.29255`** (`89.15%`) | `+3.7%` |
| **`italian`** | `0.14662` (`91.13%` top1) | **`0.13336`** (`91.81%`) | `0.14958` (`91.52%`) | **`-2.0%` KL** |
| **`chinese`** | `0.18569` (`89.17%` top1) | `0.19983` (`87.83%`) | **`0.17861`** (`88.66%`) | `+4.0%` |
| **`wikitext2`** | `0.14747` (`89.93%` top1) | `0.14079` (`89.57%`) | **`0.13991`** (`89.66%`) | `+5.4%` |
| **6-Domain Mean KL** ↓ | **`0.24522` (#1)** | `0.25437` | `0.25561` | **`-4.1%` KL** (`-3.6%` vs Q4_K_M) |
| **6-Domain Mean Top-1** ↑ | **`88.57%` (#1)** | `88.37%` | `88.53%` | **#1 overall** |

---

## Why HaloTQ Works on RDNA 3.5 (`gfx1151`)

1. **No quarter-rate 32-bit integer multiplies:** Unlike EXL3/QTIP (`0x83DCD12D`), HaloTQ's codebook hash uses 24-bit multipliers (`kA0 = 0xB5297B`, `kA1 = 0xF5A8B3`) so the compiler emits full-rate **`v_mad_u32_u24`** instead of quarter-rate `v_mul_lo_u32`.
2. **Zero-LDS decode:** Decoded weights are computed purely in registers via `(state * A + B) & 0x3F3F3F3F` summed across 4 bytes (an Irwin-Hall Gaussian approximation in `[-126, +126]`), eliminating LDS bank conflicts during decode.
3. **Half-bit rate ladder (`2.5` to `5.0 bpw`):**
   - **`B2` (`V = 2` weights/step, `step_bits ∈ {5, 6, 7, 8}`):** `2.5, 3.0, 3.5, 4.0 bpw`
   - **`1D` (`V = 1` weight/step, `step_bits ∈ {3, 4, 5}`):** `3.0, 4.0, 5.0 bpw`
4. **Native `iu8` WMMA prefill:** Because decoded codebook values are signed `int8` in `[-126, +126]` and `WHT-128` activations are quantized to symmetric `int8`, prefill runs directly on RDNA 3.5 `16×16×16` `iu8` WMMA at `~37.8 TFLOP/s` (~96% sustained TDP roof) and `M=1` decode runs at `93–100%` of LPDDR5X bandwidth.
5. **Zero-repack streaming layout:** `256×128` run-group-contiguous planar tiles allow `O_DIRECT` shard loading and future multi-NVMe expert streaming without CPU repacking.

---

## Documentation & Roadmap

- **[SPEC.md](SPEC.md):** Complete mathematical & binary specification of the `.htq` format, `halotq.json` manifest, codebook hash constants, tile layout, and reference C++ decoder.
- **Planned additions to this repository:**
  - Standalone reference C++ / Python encoder & decoder + conformance test vectors
  - Clean packaged CUDA (`sm_80`/`sm_89`/`sm_90`) and HIP (`gfx1151`) quantizer CLI
  - Optional post-hoc `+0 B` KL row-scale healing (`s_row`-only fine-tuning)
  - Multi-architecture recipes (`Hy 4.1 Flash`, `DeepSeek V4.1 Flash` NVMe-streaming `2.5–3.0 bpw`)

## License

MIT — see [LICENSE](LICENSE).
