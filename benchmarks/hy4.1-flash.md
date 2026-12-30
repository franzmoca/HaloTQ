# Hy4.1 Flash on Strix Halo

[Hy4.1 Flash](https://huggingface.co/tencent/Hy4.1-flash) is a mixture-of-experts model with 512 experts per layer. We ran
three quantizations of it on the same machine, in the same runtime.

| | Experts | Attention | Memory for weights |
|---|---|---|---:|
| **HaloTQ 4.0 bpw** | 4.0 bits | 5.0 bits | 75.4 GiB |
| **EXL3 4.0 bpw** ([Xylolabs](https://huggingface.co/Xylolabs/Hy4.1-flash-EXL3-4.0bpw)) | 4.07 bits on average | 4.07 bits on average | 74.9 GiB |
| **GGUF Q4_K_M** ([AngelSlim](https://huggingface.co/AngelSlim/Hy4.1-flash-GGUF)) | 4.5 bits | mixed | 90.9 GiB |

**In short:** HaloTQ is the fastest of the three in every row of the speed benchmark. It is closer to the original than Q4_K_M, in 15.5 GiB
less memory, and level with EXL3 on quality.

[Speed](#speed) · [Several users](#several-users) · [Real sessions](#real-sessions) · [Short Eval Bench](#short-eval-bench) ·
[Closeness to the original](#closeness-to-the-original) · [Method](#method)

## Speed

All speeds are in tokens per second. "Context" is what the model has already read when the measurement starts.

| Context | Prefill, **HaloTQ** | EXL3 | Q4_K_M | Autoregressive decode, **HaloTQ** | EXL3 | Q4_K_M |
|---:|---:|---:|---:|---:|---:|---:|
| 4,096 | **926** | 804 | 889 | **25.2** | 23.8 | 20.6 |
| 8,192 | **916** | 805 | 877 | **25.1** | 23.7 | 20.5 |
| 16,384 | **888** | 777 | 856 | **25.1** | 23.6 | 20.5 |
| 32,768 | **842** | 744 | 814 | **24.7** | 23.4 | 20.3 |

HaloTQ's prefill is 13 to 15% faster than EXL3's and 3 to 4% faster than Q4_K_M's. It decodes 6% faster than EXL3 and 22% faster than
Q4_K_M.

**DFly2.1 decode.** The drafter guesses the next tokens, and the model checks them all at once. How much that helps depends on how
predictable the text is:

| Context | Prose, **HaloTQ** | EXL3 | Q4_K_M | Copying, **HaloTQ** | EXL3 | Q4_K_M |
|---:|---:|---:|---:|---:|---:|---:|
| 4,096 | **34.5** | 32.4 | 28.7 | **111.4** | 95.4 | 91.2 |
| 8,192 | **35.4** | 32.1 | 27.8 | **119.5** | 101.7 | 96.0 |
| 16,384 | **37.7** | 29.8 | 30.9 | **112.4** | 95.7 | 90.0 |
| 32,768 | **32.0** | 30.6 | 26.2 | **107.3** | 93.1 | 81.7 |

Each format writes slightly different prose, so the drafter guesses better on some texts than on others. That is why HaloTQ's lead over
EXL3 on prose varies from 5 to 27%.

**Loading** takes 16 seconds for HaloTQ and 18 for Q4_K_M, from a cold start to a ready server. EXL3 took 52, but from a slower drive.

**Memory in use** peaks at 90.0 GiB for HaloTQ, 89.7 for EXL3 and 105.2 for Q4_K_M, with 16K tokens of context and the vision encoder.

### Several users

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/users-dark.svg">
  <img src="../assets/users-light.svg" alt="Line charts of total speed for 1 to 8 users, without and with the drafter. HaloTQ leads at every point.">
</picture>

| Users | Autoregressive, **HaloTQ** | EXL3 | Q4_K_M | DFly2.1, prose, **HaloTQ** | EXL3 | Q4_K_M | DFly2.1, copying, **HaloTQ** | EXL3 | Q4_K_M |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | **25.2** | 23.8 | 20.5 | **36.2** | 31.7 | 28.3 | **117.0** | 99.9 | 93.3 |
| 2 | **45.7** | 43.6 | 37.7 | **61.2** | 52.2 | 47.4 | **148.0** | 118.9 | 117.8 |
| 4 | **77.3** | 73.4 | 64.3 | **96.6** | 82.9 | 74.2 | **172.7** | 132.6 | 135.5 |
| 6 | **101.7** | 93.3 | 81.9 | **101.4** | 93.3 | 81.8 | **152.8** | 103.4 | 120.7 |
| 8 | **122.6** | 111.8 | 94.9 | **122.3** | 111.6 | 94.8 | **181.6** | 127.0 | 138.9 |

These are totals over all users, for decoding only. Every user sends the same prompt, so they share experts, which makes everything
faster. **People asking different things will see less.**

### Real sessions

A benchmark repeats the same request. For everyday use, we compared two similar sessions in the [pi](https://github.com/earendil-works/pi) agent, one with HaloTQ and
one with EXL3, with DFly2.1 and the model's default sampling (temperature 0.9). These are all requests with up to 48,000 tokens of context:

| | **HaloTQ** | EXL3 |
|---|---:|---:|
| Requests | 26 | 29 |
| Tokens generated, reasoning included | 36,656 | 36,830 |
| DFly2.1 decode, tok/s | **46.2** | 43.7 |
| Time per draft round, ms | **65.8** | 68.0 |
| Tokens per draft round | 3.04 | 2.98 |
| Drafts accepted | 84.7% | 83.7% |
| Prefill of about 1,000 new tokens at 38K context, tok/s | **677** | 592 |

HaloTQ decoded 6% faster. The part we can be sure of is the time per round: for drafts of the same length at the same context, EXL3 needs 4.0% more
(95% interval: 3.1 to 5.2%). The rest comes from slightly more accepted drafts, which depends on what each model happened to write.
Two sessions can't settle that part, and they say nothing about quality.

## Short Eval Bench

Can the model still do the work? We gave each version the same 115 questions from public benchmarks and
checked every answer with code. All ran with greedy decoding (temperature 0), once per version.

| Test | What it asks | Questions | BF16 | **HaloTQ** | EXL3 | Q4_K_M |
|---|---|---:|---:|---:|---:|---:|
| HumanEval | Write a Python function that passes its unit tests | 25 | 23 | 21 | **23** | 22 |
| MATH-500, levels 4–5 | Solve competition math, exact answer | 25 | 25 | 24 | **25** | **25** |
| BFCL v3 | Pick the right tool and fill in its arguments | 25 | 25 | **25** | 24 | 21 |
| IFEval | Follow precise writing instructions | 20 | 13 | **14** | **14** | 13 |
| Long context, Italian, Chinese | Find facts in 32k tokens; answer in both languages | 10 | 10 | **9** | **9** | 8 |
| Images | Read charts, tables, invoices and shapes | 10 | 9 | **9** | **9** | **9** |
| **Total** | | **115** | **105** | **102** | **104** | **98** |

**HaloTQ got every tool call right, as BF16 did.** Overall it lands three answers below the original, between EXL3 and
Q4_K_M. BF16 ran through an API, the others on Strix Halo.

## Closeness to the original

A quantized model should behave like the original, token by token. We compared all three with BF16 on 85,366 tokens.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/quality-dark.svg">
  <img src="../assets/quality-light.svg" alt="KL of EXL3 and Q4_K_M compared with HaloTQ, by category, with 95% intervals. Q4_K_M is further from BF16 overall, EXL3 is level.">
</picture>

- **Top token:** HaloTQ agrees with BF16 most often, ahead of both.
- **KL:** HaloTQ beats Q4_K_M and is level with EXL3. It leads both on code, math and tools.
- **NLL:** EXL3 leads. HaloTQ and Q4_K_M are level.

The last two columns are differences with their 95% interval. **Bold** marks the ones that are statistically clear.

### Mean KL (lower is better)

How far the whole probability distribution is from BF16's. A positive difference favours HaloTQ.

| | Tokens | HaloTQ | EXL3 | Q4_K_M | EXL3 − HaloTQ | Q4_K_M − HaloTQ |
|---|---:|---:|---:|---:|---:|---:|
| **All** | 85,366 | 0.0141 | 0.0144 | 0.0155 | +0.0003 [-0.0001, +0.0007] | **+0.0013 [+0.0009, +0.0018]** |
| All but tools | 73,440 | 0.0163 | 0.0164 | 0.0175 | +0.0001 [-0.0003, +0.0006] | **+0.0013 [+0.0007, +0.0018]** |
| Code | 12,240 | 0.0074 | 0.0080 | 0.0091 | **+0.0006 [+0.0001, +0.0012]** | **+0.0017 [+0.0011, +0.0025]** |
| Math | 12,240 | 0.0037 | 0.0041 | 0.0046 | **+0.0004 [+0.0002, +0.0006]** | **+0.0008 [+0.0006, +0.0011]** |
| Chat | 12,240 | 0.0249 | 0.0248 | 0.0258 | -0.0001 [-0.0015, +0.0014] | +0.0009 [-0.0007, +0.0027] |
| Chinese | 12,240 | 0.0246 | 0.0242 | 0.0252 | -0.0004 [-0.0020, +0.0011] | +0.0006 [-0.0010, +0.0020] |
| European | 24,480 | 0.0209 | 0.0212 | 0.0230 | +0.0003 [-0.0007, +0.0014] | **+0.0022 [+0.0010, +0.0033]** |
| Tools | 11,926 | 0.0033 | 0.0044 | 0.0050 | **+0.0012 [+0.0009, +0.0014]** | **+0.0018 [+0.0015, +0.0020]** |

### Same top token, % (higher is better)

How often the most likely token is BF16's. A negative difference favours HaloTQ.

| | Tokens | HaloTQ | EXL3 | Q4_K_M | EXL3 − HaloTQ | Q4_K_M − HaloTQ |
|---|---:|---:|---:|---:|---:|---:|
| **All** | 85,366 | 96.81 | 96.61 | 96.49 | **-0.20 [-0.32, -0.07]** | **-0.32 [-0.45, -0.19]** |
| All but tools | 73,440 | 96.57 | 96.40 | 96.29 | **-0.17 [-0.31, -0.03]** | **-0.28 [-0.42, -0.13]** |
| Code | 12,240 | 97.25 | 96.93 | 96.85 | -0.33 [-0.65, +0.00] | **-0.41 [-0.74, -0.07]** |
| Math | 12,240 | 98.24 | 97.86 | 97.88 | **-0.38 [-0.64, -0.11]** | **-0.35 [-0.59, -0.11]** |
| Chat | 12,240 | 95.10 | 95.17 | 95.05 | +0.07 [-0.28, +0.43] | -0.05 [-0.42, +0.31] |
| Chinese | 12,240 | 95.56 | 95.44 | 95.37 | -0.11 [-0.45, +0.23] | -0.19 [-0.58, +0.19] |
| European | 24,480 | 96.70 | 96.60 | 96.32 | -0.10 [-0.40, +0.20] | **-0.38 [-0.67, -0.09]** |
| Tools | 11,926 | 98.00 | 97.67 | 97.46 | **-0.34 [-0.61, -0.04]** | **-0.55 [-0.85, -0.25]** |

### NLL above BF16, nats per token (lower is better)

How much worse the model predicts the token that is actually in the text. A positive difference favours HaloTQ.

| | Tokens | HaloTQ | EXL3 | Q4_K_M | EXL3 − HaloTQ | Q4_K_M − HaloTQ |
|---|---:|---:|---:|---:|---:|---:|
| **All** | 85,366 | 0.0088 | 0.0064 | 0.0088 | **-0.0024 [-0.0041, -0.0007]** | -0.0000 [-0.0019, +0.0018] |
| All but tools | 73,440 | 0.0101 | 0.0086 | 0.0102 | -0.0015 [-0.0035, +0.0004] | +0.0001 [-0.0021, +0.0023] |
| Code | 12,240 | 0.0050 | 0.0020 | 0.0042 | **-0.0031 [-0.0058, -0.0005]** | -0.0008 [-0.0040, +0.0023] |
| Math | 12,240 | 0.0018 | 0.0010 | 0.0035 | -0.0007 [-0.0026, +0.0012] | +0.0017 [-0.0002, +0.0036] |
| Chat | 12,240 | 0.0167 | 0.0099 | 0.0146 | **-0.0069 [-0.0129, -0.0007]** | -0.0021 [-0.0092, +0.0051] |
| Chinese | 12,240 | 0.0133 | 0.0169 | 0.0126 | +0.0036 [-0.0016, +0.0089] | -0.0008 [-0.0069, +0.0052] |
| European | 24,480 | 0.0137 | 0.0130 | 0.0162 | -0.0007 [-0.0049, +0.0036] | +0.0025 [-0.0019, +0.0070] |
| Tools | 11,926 | 0.0025 | -0.0043 | 0.0017 | **-0.0068 [-0.0104, -0.0034]** | -0.0008 [-0.0037, +0.0022] |

## Method

**Speed**

- **Machine:** Ryzen AI Max+ 395 with Radeon 8060S and 128 GB, Linux 7.3, ROCm 10.1.
- **Benchmark:** 30 December 2026, Hy4 extension 0.7.0 (commit `5abd0a5`) on Gufo v0.45.0, through `gufo serve`. 2,048 tokens
  of prefill and 128 of decode, greedy, thinking off, one timed run per cell after a warm-up. The
  [extension's page](https://github.com/franzmoca/hy4-gufo-extension/blob/main/docs/hy4.1-flash/BENCHMARKS.md) has the settings and raw results.
- **Real sessions:** 30 December 2026, extension 0.7.0, one session per format, one request at a time, read from the server's log. The interval comes
  from resampling the requests. The EXL3 session went on to 72,000 tokens; all 51 of its requests average 43.8 tok/s.
- EXL3 is stored on a slower drive (PCIe 3 instead of 4).

**Quality**

- **Test text:** 312 pieces of conversation in Hy4.1's chat format. 288 are Hy4.1's own replies to prompts in code,
  math, chat, Chinese and five European languages, half of them with reasoning. 24 are recorded tool
  conversations written by another model.
- **Scored:** only tokens the model writes. User turns and tool results are left out.
- **Reference:** logits of the BF16 original.
- **Intervals:** resampled over whole pieces of text, not corrected for the number of comparisons. A few category results may be chance.
- **Calibration of HaloTQ:** 423 other texts, 478,720 tokens, 45% of them reasoning. They come from the same kinds of sources as
  the test text, with different prompts, so HaloTQ may gain less on other text.
- **Build:** 28 December 2026, before the last speed work. That changed how some values round, and perplexity did not get worse on HaloTQ and
  Q4_K_M. EXL3 was not scored again.
- **Short Eval Bench:** one greedy run of 115 questions each, so a gap of a few answers can be chance.
