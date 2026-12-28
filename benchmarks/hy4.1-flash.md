# Hy4.1 Flash

Three quantizations of [Hy4.1 Flash](https://huggingface.co/tencent/Hy4.1-flash) on one Strix Halo machine, in the same
runtime:

| | Experts | Attention | Memory for weights |
|---|---|---|---:|
| **HaloTQ 4.0 bpw** | 4.0 bits | 5.0 bits | 75.4 GiB |
| **EXL3 4.0 bpw** ([Xylolabs](https://huggingface.co/Xylolabs/Hy4.1-flash-EXL3-4.0bpw)) | 4.07 bits on average | 4.07 bits on average | 74.9 GiB |
| **GGUF Q4_K_M** ([AngelSlim](https://huggingface.co/AngelSlim/Hy4.1-flash-GGUF)) | Q4_K | mixed | 90.9 GiB |

In HaloTQ, the embeddings and small matrices are Q8_0 and the output head is BF16. The Engram table stays on disk.
Checkpoint: `4.0bpw/` in [Hy4.1-flash-HaloTQ-v4](https://huggingface.co/Tsuru93/Hy4.1-flash-HaloTQ-v4),
`weights_sha256` `96e6f7a6511a509e`.

## Quality

How closely each one follows the BF16 original, token by token.

- **Against Q4_K_M, HaloTQ is better** on KL and top-1, with 15.5 GiB less memory. NLL is no different.
- **Against EXL3 it is split.** HaloTQ is better on top-1, EXL3 on NLL, and KL is not measurably different.

The last two columns are paired differences with a 95% interval. **Bold** means the interval leaves out zero;
otherwise there is no measurable difference.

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

HaloTQ's clearest weakness is NLL on tools, where EXL3 is better. That text was written by another model.

## Right answers

115 questions graded by code, one greedy run each: programming, math, tool calls, instruction following, long
context and images.

| BF16 (API) | EXL3 | HaloTQ | Q4_K_M |
|---:|---:|---:|---:|
| 105 | 104 | 102 | 98 |

**Don't rank them by this.** With one run each, gaps this small can be chance. EXL3 and Q4_K_M ran on an earlier build of
the runtime.

## Speed

Being measured on the release build.

## Method

- **Test text:** 312 pieces of conversation in Hy4.1's chat format. 288 are Hy4.1's own replies to prompts in code,
  math, chat, Chinese and five European languages, half of them with reasoning. 24 are recorded tool
  conversations written by another model.
- **Scored:** only tokens the model writes. User turns and tool results are left out.
- **Reference:** logits of the BF16 original, computed on a rented GPU.
- **Calibration of HaloTQ:** 423 other texts, 478,720 tokens, 45% of them reasoning.
