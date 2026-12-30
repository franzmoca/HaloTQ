# How HaloTQ was designed

HaloTQ started with a question: what is the best way to store a large mixture-of-experts model on a Strix Halo
machine? This is how we answered it.

## Measure the chip first

| Measured on a Radeon 8060S (`gfx1151`) | |
|---|---:|
| Memory read | 240 GB/s |
| int8 matrix multiply | 57 TOPS |
| FP16 matrix multiply | 55 TFLOPS |

At 240 GB/s, each of the 80 SIMD units receives about one byte per cycle. That is the whole budget:

| Bits per weight | Cycles to decode 32 weights |
|---:|---:|
| 4 | 15.5 |
| 2 | 7.7 |

A decoder that fits is free, because the GPU would have waited for memory anyway. A decoder that doesn't fit slows
everything down. So every instruction had to earn its place.

## Borrow the best ideas

We took apart the formats closest to what we wanted: Radiance IQR, Ciruai CVQ, EXL3, Halogen, ROCmFP4 and GGUF.
Two fitted this chip particularly well.

- **Radiance IQR** showed that a trellis codebook can be computed instead of looked up, with full-speed 24-bit
  multiplies.
- **Ciruai CVQ** showed that one trellis step can give two weights, which opens up half-bit sizes. But its decoder used
  a 32-bit multiply and a table.

Nobody had put the two together. That became `B2`: CVQ's two weights per step, decoded IQR's way.

## Find the second hash

`B2` needs two values from one state, and they must not be related, or the second adds little. We screened 4,096
multipliers and tested the best ones on real model weights with the full encoder. In the pair we chose, the two
values have a correlation of 0.004.

At 2 bits per weight, it left `B2` within **0.07%** of the error of the one-weight trellis. Half-bit sizes came almost
for free.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/codebook-dark.svg">
  <img src="assets/codebook-light.svg" alt="Left: the values of all 65,536 states form a bell curve. Right: the two weights of each state form a round cloud, so they are unrelated.">
</picture>

A cheaper version, `B1`, got both values from one hash. It was no faster and less accurate, so we dropped it.

## Spend the bits where they count

We tried the recipe on a real layer of Hy4.1 Flash first. At 4.0 bits, HaloTQ's experts had **17.5% less error than
Q4_K**, which uses 4.5.

Attention gets 5 bits. It is small, so the extra bit costs only about 0.5 GiB in the whole model.

## Quantize with care

Rounding each weight to the nearest code is not enough. The quantizer goes through the model layer by layer:

1. It runs real text through the layers already quantized, so each layer learns to live with the errors before it.
2. It measures which inputs matter together, for each of the 512 experts on its own. Tokens count more when the
   router gives that expert more weight.
3. It quantizes column by column, the most important first, and passes each error on to the columns still to come.
4. It searches all 65,536 trellis states for the best path.
5. It adjusts each row's scale at the end, so outputs keep their strength.

## Calibrate on what the model really does

The text used for calibration matters as much as the algorithm. Our first full run used mostly web pages. The current
one uses 478,720 tokens of conversations, code, math, tool calls and several languages, many written by Hy4.1
itself. **45% of it is reasoning**, because that is what this model spends its time on.

Nothing else changed: same recipe, same size, same speed. KL from BF16 fell by 10%, in all six categories we test.

## Then make it fast

The first kernels ran prefill at 606 tokens per second. The same layout now reaches 1,074, on a prompt of 2,048 tokens.

- **Decode** uses 93 to 100% of the memory bandwidth in a profile of the whole model.
- **Verifying drafts** reads each weight once for all the drafted tokens, and gives results bit-identical to decoding one
  token at a time.
- **Prefill** decodes weights straight into int8 matrix instructions, in tiles large enough that each weight is decoded once for 256
  tokens in the biggest attention matrices.
- **Loading** copies the file to the GPU as it is.

## What didn't work

- **More bits for popular experts,** when streaming a model from disk. They filled the cache, and disk traffic rose by
  42%.
- **An importance matrix instead of full statistics.** It's much quicker to make, but on a test layer full
  statistics removed more than 80% of the error it left.
- **Reading weights ahead while checking drafts.** It used too many registers and was 3% slower.
- **Training the row scales afterwards.** Our first attempt made the model worse. We'd like to try again.
