# HaloTQ

**A weight format built from scratch for AMD Strix Halo.**

Strix Halo puts 128 GB of memory next to a capable GPU, enough to run models that normally need a server. But the
best low-bit formats were designed for NVIDIA cards, and the most common one, GGUF, for running everywhere. We wanted
to know what a format would look like if it was designed for this chip and nothing else.

HaloTQ is the answer: **the accuracy of a trellis code, at a speed that beats plain 4-bit GGUF.**

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/speed-dark.svg">
  <img src="assets/speed-light.svg" alt="Bar charts of prompt, decode and drafter speed for HaloTQ, EXL3 and Q4_K_M. HaloTQ is fastest in all four.">
</picture>

[Results](#hy41-flash-at-4-bits) · [Try it](#try-it) · [How it works](#how-it-works) · [Look inside a checkpoint](#look-inside-a-checkpoint) ·
[Questions](#questions)

| Read more | |
|---|---|
| [Benchmarks](benchmarks/hy4.1-flash.md) | Every speed and quality result, and how it was measured |
| [Design](DESIGN.md) | How we got here, and what didn't work |
| [Specification](SPEC.md) | Everything needed to write a decoder |
| [Reference decoder](reference/halotq.py) | The specification in 120 lines of NumPy |

## Hy4.1 Flash at 4 bits

[Hy4.1 Flash](https://huggingface.co/tencent/Hy4.1-flash) is Tencent's mixture-of-experts model with 512 experts per
layer. This is how three versions of it run on the same Strix Halo machine:

| | **HaloTQ 4.0 bpw** | EXL3 4.0 bpw | GGUF Q4_K_M |
|---|---:|---:|---:|
| Prefill, tok/s | **926** | 804 | 889 |
| Autoregressive decode, tok/s | **25.2** | 23.8 | 20.6 |
| DFly2.1 decode, prose, tok/s | **34.5** | 32.4 | 28.7 |
| DFly2.1 decode, copying text, tok/s | **111.4** | 95.4 | 91.2 |
| Autoregressive decode, 8 users in total, tok/s | **122.6** | 111.8 | 94.9 |
| Memory for weights, GiB | 75.4 | **74.9** | 90.9 |
| Same top token as BF16 | **96.81%** | 96.61% | 96.49% |
| KL from BF16 (lower is better) | **0.0141** | 0.0144 | 0.0155 |
| NLL above BF16 (lower is better) | 0.0088 | **0.0064** | 0.0088 |

- **Against Q4_K_M:** 22% faster decoding, closer to the original model, and 15.5 GiB of memory back for context,
  images or a drafter.
- **Against EXL3:** 15% faster prefill and 6% faster decoding in the same memory. Quality is level: HaloTQ matches BF16's
  top token more often, EXL3 is ahead on NLL, and the difference in KL is too small to measure.
- **In real use:** in two similar agent sessions with the drafter, HaloTQ decoded at [46.2 tok/s and EXL3 at 43.7](benchmarks/hy4.1-flash.md#real-sessions).

Speeds are for one user after 4,096 tokens of context, unless the row says otherwise. DFly2.1
is Tencent's drafter for speculative decoding.
[All results, by context length, users and kind of text](benchmarks/hy4.1-flash.md)

## Try it

You need a Strix Halo machine with 128 GB, Linux and a fast SSD with 137 GiB free. HaloTQ runs in
[Gufo](https://github.com/gufo-org/gufo) with the [Hy4 extension](https://github.com/franzmoca/hy4-gufo-extension), version 0.7.0
or later.

```sh
# 1. The extension
gufo extension install https://github.com/franzmoca/hy4-gufo-extension@v0.7.0 --yes

# 2. The model, with its drafter and vision encoder
hf download Tsuru93/Hy4.1-flash-HaloTQ-v4 --local-dir Hy4.1-flash-HaloTQ-v4

# 3. An OpenAI-compatible server
gufo serve llm -m Hy4.1-flash-HaloTQ-v4/4.0bpw \
  --mmproj Hy4.1-flash-HaloTQ-v4/vision/mmproj-Hy4.1-flash-BF16.gguf \
  --dfly-model Hy4.1-flash-HaloTQ-v4/drafter/Hy4.1-flash-DFly2.1.safetensors
```

59 GiB of the download is the model's Engram table, which stays on the SSD. If you already have AngelSlim's `Q4_K_M`, you have
that table too: the [model page](https://huggingface.co/Tsuru93/Hy4.1-flash-HaloTQ-v4) explains how to reuse it.

## Why Strix Halo needs its own format

When a model generates text, the GPU spends most of its time waiting for weights to arrive from memory. Strix Halo
reads about 240 GB/s, a fraction of a big graphics card, but it has a lot of compute for each byte it reads. That
changes what a good format looks like: **spend compute to read fewer bytes.**

There is a budget, though. At 4 bits per weight, each SIMD unit has about **15 cycles to decode 32 weights**. Go over it
and memory sits idle. And this chip has its own rules:

| On Strix Halo | So HaloTQ |
|---|---|
| 32-bit integer multiplies run at a quarter of full speed | decodes with 24-bit multiplies, at full speed |
| Table lookups from many lanes collide | has no tables: weights are computed |
| There are no FP4 or FP8 matrix instructions | decodes to int8, which has both fast dot products and matrix instructions |
| Rearranging weights at load time costs time and memory | stores them in the order the GPU reads them |

EXL3's trellis is excellent, but its decoder needs the slow 32-bit multiply and a transform on both sides of
every matrix. Q4_K is simple to decode, but larger and less accurate. HaloTQ was made to have neither problem.

## How it works

```mermaid
flowchart LR
    X["Activations"] --> H["Rotate once<br/>and convert to int8"]
    W["Packed weights"] --> D["Compute the weights<br/>from a 16-bit state"]
    H --> M["int8 dot products"]
    D --> M
    M --> S["One scale per row"]
```

**1. Rotate.** Some weights are much larger than the rest of their row, and they ruin low-bit formats. A Hadamard transform
over 128 inputs spreads them out, so one codebook fits the whole model. In one attention matrix of Hy4.1 Flash, the largest
weight goes from 16 times the average size of its row to 4 times. We rotate only the input side, so the output needs no work at all.

**2. Walk a trellis.** A plain 4-bit code picks one of 16 values. In HaloTQ, each code moves a 16-bit state, and the state
gives the weight. The same 4 bits choose a path through 65,536 states, so the encoder can find a much better fit.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/trellis-dark.svg">
  <img src="assets/trellis-light.svg" alt="Three decoding steps. Each shifts four new bits into a 16-bit state, and the state is turned into a weight.">
</picture>

**3. Compute the codebook.** One multiply-add, one mask and one dot product turn a state into a weight and apply it.
Everything stays in registers.

**4. Take two weights a step.** The `B2` modes get two weights from each state. That makes half-bit sizes possible, such
as 2.5 and 3.5 bits, and halves the number of steps.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/codebook-dark.svg">
  <img src="assets/codebook-light.svg" alt="Left: the values of all 65,536 states form a bell curve. Right: the two weights of each state form a round cloud, so they are unrelated.">
</picture>

The result: in a profile of the whole model, HaloTQ's decode kernels used **93 to 100% of the memory bandwidth**.

[How we got there, and what didn't work](DESIGN.md)

## Seven bit rates

| Mode | Bits per weight | Made for |
|---|---|---|
| `B2_5`, `B2_6`, `B2_7`, `B2_8` | 2.5, 3.0, 3.5, 4.0 | Mixture-of-experts layers |
| `1D_3`, `1D_4`, `1D_5` | 3.0, 4.0, 5.0 | Attention and dense layers |

Hy4.1 Flash uses 4.0 bits for its experts and 5.0 for attention. The other sizes are specified and tested in the decoder, but no
model has been released with them yet.

## Look inside a checkpoint

You can decode real weights on any computer with Python and NumPy, without the full download. This fetches the first
layer (180 MiB) and turns one of its matrices back into numbers:

```sh
hf download Tsuru93/Hy4.1-flash-HaloTQ-v4 4.0bpw/halotq.json 4.0bpw/layer_00.htq --local-dir hy4.1-halotq
python3 reference/halotq.py hy4.1-halotq/4.0bpw                          # every tensor, with its shape and size
python3 reference/halotq.py hy4.1-halotq/4.0bpw blk.0.attn_q_b.weight    # one matrix, decoded
```

`python3 reference/test_halotq.py` checks the decoder in all seven modes against the runtime's own.

## Questions

**Does it work in llama.cpp, or on other GPUs?** No. The only runtime is the Gufo extension, and its kernels are written for
Strix Halo (`gfx1151`). The [specification](SPEC.md) is open, so others can be written.

**Can I quantize my own model?** Not yet. Releasing the quantizer is next.

**Will it fit with less than 128 GB?** Not this model: its weights alone take 75.4 GiB.

**Does the drafter change the answers?** No. With greedy decoding, the replies are the same with and without it.

**What comes next?** The quantizer, smaller sizes, and DeepSeek V4.1 Flash streamed from SSD.

If you run it on your machine, [tell us how it goes](https://github.com/franzmoca/HaloTQ/issues).

## Standing on

HaloTQ combines ideas from people who published theirs:

- [Radiance IQR](https://radiance.stilldeadco.de/whitepapers/): the computed trellis, the one-sided 128-point rotation
  and one scale per row. HaloTQ's first hash uses IQR's constants.
- [Ciruai CVQ](https://huggingface.co/ciruai/Mistral-5-Flash-422B-A24B-Ciru-MASTERCLASS): two weights per trellis step.
- QTIP and [EXL3](https://github.com/turboderp-org/exllamav3): trellis codes for language models.
- [Halogen](https://github.com/doctorjei/functional-spec-halogen): how to run mixture-of-experts layers well on this GPU.
- FITQ: the energy correction in our quantizer.

The name is Strix **Halo** + **T**ransform **Q**uantization. MIT licensed, see [LICENSE](LICENSE). Model weights keep their
own license.
