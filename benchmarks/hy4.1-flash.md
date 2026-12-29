# Hy4.1 Flash on Strix Halo

[Hy4.1 Flash](https://huggingface.co/tencent/Hy4.1-flash) is a mixture-of-experts model with 512 experts per layer. We ran
three quantizations of it on the same machine, in the same runtime.

| | Experts | Attention | Memory for weights |
|---|---|---|---:|
| **HaloTQ 4.0 bpw** | 4.0 bits | 5.0 bits | 75.4 GiB |
| **EXL3 4.0 bpw** ([Xylolabs](https://huggingface.co/Xylolabs/Hy4.1-flash-EXL3-4.0bpw)) | 4.07 bits on average | 4.07 bits on average | 74.9 GiB |
| **GGUF Q4_K_M** ([AngelSlim](https://huggingface.co/AngelSlim/Hy4.1-flash-GGUF)) | 4.5 bits | mixed | 90.9 GiB |

**In short:** HaloTQ is the fastest of the three, level with EXL3 only on free writing with the drafter. It is closer to the original than Q4_K_M, in 15.5
GiB less memory, and level with EXL3 on quality.

## Speed

| Tokens per second | **HaloTQ** | EXL3 | Q4_K_M | Against EXL3 | Against Q4_K_M |
|---|---:|---:|---:|---:|---:|
| Prefill, 64 tokens | **347** | 298 | 289 | +16% | +20% |
| Prefill, 256 tokens | **721** | 610 | 638 | +18% | +13% |
| Prefill, 512 tokens | **867** | 765 | 796 | +13% | +9% |
| Prefill, 2,048 tokens | **988** | 886 | 981 | +12% | +1% |
| Decode, sampled | **25.5** | 24.3 | 20.8 | +5% | +23% |
| Coding agent, with DFly2.1 | **51.6** | 47.6 | 42.2 | +8% | +22% |
| Free writing, with DFly2.1 | **31.7** | 31.6 | 27.4 | level | +16% |

HaloTQ also loads fastest: 14 seconds from an NVMe drive, against 18 for Q4_K_M and 40 for EXL3.

The drafter shines on agent work: code and tool calls are easy to guess, so HaloTQ goes from 25.6 tok/s to over 50. On free
writing it reaches 31.7.

**Several users.** All tokens written divided by the total time, reading the prompts included:

| Tokens per second, all users | **HaloTQ** | EXL3 | Q4_K_M |
|---|---:|---:|---:|
| Coding agent, 1 user | **37.8** | 35.0 | 31.5 |
| Coding agent, 4 users | **58.5** | 54.1 | 49.5 |
| Free writing, 4 users | **56.5** | 51.9 | 47.4 |

Every user sends different requests. Users who write the same text share experts and go much faster, so compare these with
other benchmarks only if they do the same.

Measured on 28 December 2026 on an idle machine, with the same build and drive for all three. Prefill and decode are from
`gufo bench`; the drafter runs go through `gufo serve` at temperature 0.9. The coding agent is a recorded session of 53 requests, up to 10,700
tokens long; free writing is ten prompts of up to 512 tokens. With four users, free writing stops at
256 tokens. All use DFly2.1, one run each.

## Right answers

Can the model still do the work? We gave each version the same 115 questions from public tests, with greedy decoding,
and checked every answer with code.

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

- **Test text:** 312 pieces of conversation in Hy4.1's chat format. 288 are Hy4.1's own replies to prompts in code,
  math, chat, Chinese and five European languages, half of them with reasoning. 24 are recorded tool
  conversations written by another model.
- **Scored:** only tokens the model writes. User turns and tool results are left out.
- **Reference:** logits of the BF16 original.
- **Calibration of HaloTQ:** 423 other texts, 478,720 tokens, 45% of them reasoning.
