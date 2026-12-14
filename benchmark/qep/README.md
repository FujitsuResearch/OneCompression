# QEP + GPTQ vs. QEP + JointQ

Both methods use symmetric quantization with architecture-aware QEP. JointQ regularization and its automatic retry are disabled. The tables compare dequantized weights on WikiText-2 test perplexity (PPL; lower is better) and mean zero-shot accuracy across six tasks (higher is better). Quant time is the sum of per-layer quantization times in seconds, not the elapsed time for the full run. All runs used an NVIDIA B200.

## Scoring and provenance

To compute the accuracy columns from `metrics.json`, select the following lm-eval keys for each model (original or dequantized):

| Tasks | Score key |
|---|---|
| `arc_challenge`, `arc_easy`, `piqa`, `hellaswag` | `acc_norm,none` |
| `winogrande`, `boolq` | `acc,none` |

For **Accuracy Avg.**, take the unweighted arithmetic mean of the six selected scores before rounding to four decimal places.

The published runs used OneComp 1.5.0, PyTorch 2.11.0+cu130 and CUDA 13.0 on an NVIDIA B200. The benchmark records do not identify the exact model/tokenizer revisions, dataset snapshots (C4 calibration, WikiText-2 and the six accuracy tasks), or lm-eval version. For new comparisons, record these identifiers alongside `metrics.json` and use the same revisions and versions for both methods. A local model path alone does not identify a revision.

## Meta-Llama-3-8B

Unquantized baseline: PPL 6.14, mean accuracy 0.7442.

| Setting | GPTQ PPL | JointQ PPL | GPTQ mean accuracy | JointQ mean accuracy | GPTQ quant time (s) | JointQ quant time (s) |
|---|---:|---:|---:|---:|---:|---:|
| 4-bit / g128 | 6.64 | **6.56** | 0.7311 | **0.7381** | **287.1** | 1039.4 |
| 4-bit / per-channel | 7.67 | **7.46** | 0.7229 | **0.7256** | **280.8** | 852.9 |
| 3-bit / g128 | 8.91 | **8.59** | 0.6836 | **0.6931** | **314.7** | 1088.8 |
| 3-bit / per-channel | **20.56** | 28.07 | 0.5374 | **0.5959** | **278.9** | 1122.2 |

Per-task results: [QEP + GPTQ](gptq/README.md#meta-llama-3-8b) and [QEP + JointQ](jointq/README.md#meta-llama-3-8b).

## Qwen3-8B

Unquantized baseline: PPL 9.73, mean accuracy 0.7403.

| Setting | GPTQ PPL | JointQ PPL | GPTQ mean accuracy | JointQ mean accuracy | GPTQ quant time (s) | JointQ quant time (s) |
|---|---:|---:|---:|---:|---:|---:|
| 4-bit / g128 | 10.20 | **10.18** | 0.7281 | **0.7287** | **287.2** | 1943.8 |
| 4-bit / per-channel | **10.73** | 11.46 | 0.7166 | **0.7219** | **293.0** | 1288.2 |
| 3-bit / g128 | **12.13** | 12.76 | 0.6888 | **0.6968** | **284.3** | 1766.7 |
| 3-bit / per-channel | **19.29** | 33.70 | 0.6195 | **0.6352** | **263.7** | 1418.9 |

Per-task results: [QEP + GPTQ](gptq/README.md#qwen3-8b) and [QEP + JointQ](jointq/README.md#qwen3-8b).
