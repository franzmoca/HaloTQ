# HaloTQ

HaloTQ is a weight quantization format for large language models on **AMD Strix Halo** (`gfx1151`). It stores weights
at 2.5 to 5 bits each, in a layout made for this GPU's compute units and memory.

The first model is [Hy4.1 Flash](https://huggingface.co/tencent/Hy4.1-flash), a mixture-of-experts model that needs
75 GiB of memory at about 4 bits per weight.

> **Status: experimental.** One model, one GPU, one runtime. The format may still change.

## Results

Hy4.1 Flash against its BF16 original, over 85,366 tokens written by the model:

| | HaloTQ 4.0 bpw | EXL3 4.0 bpw | GGUF Q4_K_M |
|---|---:|---:|---:|
| Mean KL from BF16 (lower is better) | **0.0141** | 0.0144 | 0.0155 |
| Same top token as BF16 | **96.81%** | 96.61% | 96.49% |
| NLL above BF16 (lower is better) | 0.0088 | **0.0064** | 0.0088 |
| Memory for weights | 75.4 GiB | **74.9 GiB** | 90.9 GiB |

HaloTQ is closer to BF16 than Q4_K_M in 15.5 GiB less memory. Against EXL3 the result is split: HaloTQ picks
BF16's top token slightly more often, EXL3 has the better NLL, and the KL difference is too small to measure.

[All results, intervals and method](benchmarks/hy4.1-flash.md)

## How it works

```mermaid
flowchart LR
    W["Packed weights"] --> D["Trellis decode<br/>in registers"]
    X["Activations"] --> H["Hadamard transform<br/>and int8"]
    D --> M["int8 dot products"]
    H --> M
    M --> S["Row scale"]
```

1. **Rotate.** A Hadamard transform over every 128 inputs spreads outliers, so one fixed codebook fits every matrix.
   Only the input side is rotated, so outputs need no transform.
2. **Code with a trellis.** Each code depends on the ones before it, which gives more precision for the same bits. The
   values come from a small formula, not a table, so decoding needs no table lookups.
3. **Store for the GPU.** Weights are packed in the order the kernels read them, and load without repacking.

**Why Strix Halo needs this:** its GPU has a lot of compute for its memory bandwidth, so decoding a compact format can
cost less time than reading a larger one. It has no FP4 or FP8 matrix instructions, and 32-bit integer multiplies are
slow. HaloTQ decodes to int8 and needs only 24-bit multiplies.

## Bit rates

| Mode | Bits per weight | Meant for |
|---|---|---|
| `B2_5`, `B2_6`, `B2_7`, `B2_8` | 2.5, 3.0, 3.5, 4.0 | Experts |
| `1D_3`, `1D_4`, `1D_5` | 3.0, 4.0, 5.0 | Attention and dense layers |

The Hy4.1 Flash checkpoint uses `B2_8` and `1D_5`. The other modes work, but have not been tested on a whole model.

## Use it

| | |
|---|---|
| Runtime | [hy4-gufo-extension](https://github.com/franzmoca/hy4-gufo-extension) for Gufo, on Linux |
| Weights | [Hy4.1-flash-HaloTQ-v4](https://huggingface.co/Tsuru93/Hy4.1-flash-HaloTQ-v4) on Hugging Face |
| Hardware | Strix Halo with 128 GB, and a fast SSD |

Setup instructions are on the model page.

## In this repository

- [SPEC.md](SPEC.md): the format, in enough detail to write a decoder.
- [reference/halotq.py](reference/halotq.py): a decoder in plain NumPy, to check another one against.
- [benchmarks/hy4.1-flash.md](benchmarks/hy4.1-flash.md): results for Hy4.1 Flash.

The quantizer is not released yet.

## Name and license

Strix **Halo** + **T**ransform **Q**uantization. MIT, see [LICENSE](LICENSE). Model weights keep their own license.
