# Hy 4.1 Flash Benchmarks (`gfx1151` — AMD Strix Halo)

Head-to-head evaluation of **`tencent/Hy4.1-flash`** quantized with **HaloTQ v3** (`B2_8` 4.0 bpw MoE + `1D_5` 5.0 bpw attention + `Q8_0` trunk + `BF16` LM head with 2-bit screened head + shared disk-backed `FP8` Engram) against `Q4_K_M` (GGUF) and `EXL3 4.0bpw`.

- **Hardware:** AMD Strix Halo — Radeon 8060S (`gfx1151`, 40 CUs, 128 GiB LPDDR5X-8000, ~238 GB/s DRAM peak)
- **Runtime:** Same Gufo `hy4flash` binary for all three formats (`0` kernel spills)
- **Checkpoint:** [`Tsuru93/Hy4.1-flash-HaloTQ-v3`](https://huggingface.co/Tsuru93/Hy4.1-flash-HaloTQ-v3) (`75.28 GiB` weights / `75.39 GiB` resident, `weights_sha256=3827014ae5193665`)

---

## 1. Speed & Memory Footprint

### `gufo bench` (Clean Unprofiled, Idle GPU)

| Metric | `Q4_K_M` (GGUF) | `EXL3 4.0bpw` | **HaloTQ v3** | HaloTQ v3 vs EXL3 | HaloTQ v3 vs Q4_K_M |
|---|---:|---:|---:|---:|---:|
| **Resident GPU RAM** ↓ | `90.91 GiB` | `74.86 GiB` | **`75.39 GiB`** | `+0.53 GiB` | **`-15.52 GiB`** |
| **Load Time** ↓ | `17.5 s` | `49.2 s` | **`12.2 s`** | **`4.03×` faster** | **`1.43×` faster** |
| **Prefill `pp64`** ↑ | `289.92 tok/s` | `297.85 tok/s` | **`348.92 tok/s`** | **`+17.1%`** | **`+20.4%`** |
| **Prefill `pp256`** ↑ | `638.09 tok/s` | `609.29 tok/s` | **`721.56 tok/s`** | **`+18.4%`** | **`+13.1%`** |
| **Prefill `pp512`** ↑ | `795.30 tok/s` | `766.21 tok/s` | **`872.35 tok/s`** | **`+13.9%`** | **`+9.7%`** |
| **Prefill `pp2048`** ↑ | `990.38 tok/s` | `905.17 tok/s` | **`997.85 tok/s`** | **`+10.2%`** | **`+0.75%`** |
| **Sampled AR (`T=0.7, k=40, p=0.9`)** ↑ | `20.66 tok/s` | `24.10 tok/s` | **`25.39 tok/s`** | **`+5.4%`** | **`+22.9%`** |

### Live `gufo serve` with DFly 2.1 Speculative Drafter (6 Diverse Prompts × 256 Tokens)

| Regime | **HaloTQ v3 (`screen=1`)** | `EXL3 4.0bpw` | HaloTQ v3 (`screen=0`) | HaloTQ v3 vs EXL3 |
|---|---:|---:|---:|---|
| **Greedy (`T=0`)** | **`37.62 tok/s`** (`65.74 ms/rd`, `56.6%` acc) | `37.20 tok/s` (`67.58 ms/rd`, `57.8%` acc) | `36.15 tok/s` (`68.42 ms/rd`) | **`+1.1%`** (`-1.84 ms/rd`) |
| **Sampled (`T=0.7, k=40, p=0.9`)** | **`36.77 tok/s`** (`67.27 ms/rd`, `54.8%` acc) | `36.53 tok/s` (`68.70 ms/rd`, `57.9%` acc) | `35.57 tok/s` (`70.10 ms/rd`) | **`+0.7%`** (`-1.43 ms/rd`) |
| **Hy4.1 Default (`T=0.9, k=-1, p=1`)** | **`36.42 tok/s`** (`66.73 ms/rd`, `51.7%` acc) | `34.69 tok/s` (`72.11 ms/rd`, `50.8%` acc) | `32.73 tok/s` (`72.42 ms/rd`) | **`+5.0%`** (`-5.38 ms/rd`, `+0.9%` acc) |

---

## 2. Quality — 6-Domain Exact BF16 KL Divergence (`24,552` Tokens)

All checkpoints scored identically via `hy4_eval_probe` against exact BF16 logits from `tencent/Hy4.1-flash` (`4,092` scored tokens per domain, same disk-backed FP8 Engram shard):

| Domain (`BF16 PPL`) | **HaloTQ v3** (`75.3 GiB`) | `Q4_K_M` (`90.9 GiB`) | `EXL3 4.0bpw` (`74.9 GiB`) | HaloTQ v3 vs EXL3 |
|---|---:|---:|---:|---:|
| **`code`** (`73.86`) | **`0.46053`** (`83.33%` top1) | `0.49877` (`82.65%`) | `0.50587` (`83.09%`) | **`-9.0%` KL** |
| **`math_think`** (`30.66`) | **`0.22757`** (`89.17%` top1) | `0.23991` (`89.57%`) | `0.26715` (`89.10%`) | **`-14.8%` KL** |
| **`chat_tools`** (`20.73`) | `0.30346` (`88.66%` top1) | `0.31357` (`88.76%`) | **`0.29255`** (`89.15%`) | `+3.7%` |
| **`italian`** (`10.90`) | `0.14662` (`91.13%` top1) | **`0.13336`** (`91.81%`) | `0.14958` (`91.52%`) | **`-2.0%` KL** |
| **`chinese`** (`56.97`) | `0.18569` (`89.17%` top1) | `0.19983` (`87.83%`) | **`0.17861`** (`88.66%`) | `+4.0%` |
| **`wikitext2`** (`20.90`) | `0.14747` (`89.93%` top1) | `0.14079` (`89.57%`) | **`0.13991`** (`89.66%`) | `+5.4%` |
| **6-Domain Mean KL** ↓ | **`0.24522` (#1)** | `0.25437` | `0.25561` | **`-4.1%` KL** (`-3.6%` vs Q4_K_M) |
| **6-Domain Mean Top-1** ↑ | **`88.57%` (#1)** | `88.37%` | `88.53%` | **#1 overall** |

- **Chunk invariance (`hy4_eval_probe --chunkcheck 399`):** `113/113 same top, max |dlogit| 0.0000, mean KL 0.000000`.
