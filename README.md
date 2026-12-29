# HaloTQ

**A weight format built from scratch for AMD Strix Halo.**

Strix Halo puts 128 GB of memory next to a capable GPU, enough to run models that normally need a server. But the
best low-bit formats were designed for NVIDIA cards, and the most common one, GGUF, for running everywhere. We wanted
to know what a format would look like if it was designed for this chip and nothing else.

HaloTQ is the answer: **the accuracy of a trellis code, at a speed that beats plain 4-bit GGUF.**

## Hy4.1 Flash at 4 bits

| | **HaloTQ** | EXL3 4.0 bpw | GGUF Q4_K_M |
|---|---:|---:|---:|
| Decode | **25.5 tok/s** | 24.3 | 20.8 |
| Coding agent, with the DFly2.1 drafter | **51.6 tok/s** | 47.6 | 42.2 |
| Prefill, 512 tokens | **867 tok/s** | 765 | 796 |
| Prefill, 2,048 tokens | **988 tok/s** | 886 | 981 |
| Same top token as BF16 | **96.81%** | 96.61% | 96.49% |
| KL from BF16 (lower is better) | **0.0141** | 0.0144 | 0.0155 |
| Memory for weights | 75.4 GiB | **74.9 GiB** | 90.9 GiB |

- **Against Q4_K_M:** 23% faster decoding, closer to the original model, and 15.5 GiB of memory back for context,
  images or a drafter.
- **Against EXL3:** faster prefill, decoding and agent work, level on free writing with the drafter, and level on quality.
  HaloTQ matches BF16's top token more often, EXL3 is ahead on NLL.

[Every category and how it was measured](benchmarks/hy4.1-flash.md)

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

1. **Rotate.** A few weights in every matrix are much larger than the rest, and they ruin low-bit formats. A Hadamard
   transform over 128 inputs spreads them out, so one codebook fits the whole model. We rotate only the input side, so
   the output needs no work at all.
2. **Walk a trellis.** A plain 4-bit code picks one of 16 values. In HaloTQ, each code moves a 16-bit state, and the state
   gives the weight. The same 4 bits choose a path through 65,536 states, so the encoder can find a much better fit.
3. **Compute the codebook.** One multiply-add, one mask and one dot product turn a state into a weight and apply it.
   Everything stays in registers.
4. **Take two weights a step.** The `B2` modes get two weights from each state. That makes half-bit sizes possible, such
   as 2.5 and 3.5 bits, and halves the number of steps.

The result: in a profile of the whole model, HaloTQ's decode kernels used **93 to 100% of the memory bandwidth**.

[How we got there, and what didn't work](DESIGN.md)

## Seven bit rates

| Mode | Bits per weight | Made for |
|---|---|---|
| `B2_5`, `B2_6`, `B2_7`, `B2_8` | 2.5, 3.0, 3.5, 4.0 | Mixture-of-experts layers |
| `1D_3`, `1D_4`, `1D_5` | 3.0, 4.0, 5.0 | Attention and dense layers |

Hy4.1 Flash uses 4.0 bits for its experts and 5.0 for attention.

## Try it

You need a 128 GB Strix Halo machine with Linux and a fast SSD.

- **Weights:** [Hy4.1-flash-HaloTQ-v4](https://huggingface.co/Tsuru93/Hy4.1-flash-HaloTQ-v4)
- **Runtime:** [hy4-gufo-extension](https://github.com/franzmoca/hy4-gufo-extension) for Gufo

## Build on it

- [SPEC.md](SPEC.md) has everything needed to write a decoder.
- [reference/halotq.py](reference/halotq.py) is one, in 120 lines of NumPy.

Next: releasing the quantizer, smaller sizes, and DeepSeek V4.1 Flash streamed from SSD.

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
