# QEP + GPTQ

This benchmark runs symmetric GPTQ with `Runner(qep=True)`. Run each setting below once for Llama-3-8B and once for Qwen3-8B (eight runs). Each invocation quantizes one model at one setting.

| `bits` | `group_size` | Quantization |
|---:|---:|---|
| 4 | `128` | 4-bit, groups of 128 input channels |
| 4 | `null` | 4-bit, per-channel |
| 3 | `128` | 3-bit, groups of 128 input channels |
| 3 | `null` | 3-bit, per-channel |

## Run one setting

From this directory, use an environment with OneComp, Hydra and the evaluation dependencies installed. Point `model_path` to the local model weights and tokenizer, and make the calibration and evaluation datasets available. For example:

```bash
python qep_benchmark.py model_path=/models/Qwen3-8B bits=3 group_size=null \
    output_dir=results/qwen3-8b/3bit_pc
```

For another supported model, change `model_path`. Use a fresh `output_dir` for each run or omit it to use a timestamped directory under `results/`. Relative output paths are resolved from the invocation directory. See [conf/benchmark.yaml](conf/benchmark.yaml) for defaults.

## Experimental conditions

- **Quantization:** BF16 model, symmetric GPTQ, `actorder=False`, `calc_quant_error=False`. The script maps `group_size=null` to GPTQ's `groupsize=-1` for per-channel quantization.
- **QEP:** Architecture-aware (`qep.general=false`) with FP32 statistics, `percdamp=0.01` and `perccorr=0.5`. The `mlp.down_proj` weights are quantized without QEP correction.
- **Calibration:** C4, 1,024 samples of 2,048 tokens, `drop_rand`, seed 0. Document shuffling and chunked calibration are disabled.

For comparison with [QEP + JointQ](../jointq/README.md), use the same GPU type, software versions, model revision, dataset snapshots, calibration, QEP and evaluation settings. For other architectures, check support before switching both methods to `qep.general=true`.

## Evaluation and outputs

By default, the benchmark evaluates the original and dequantized models on WikiText-2 test perplexity and zero-shot accuracy for ARC-Easy, ARC-Challenge, PIQA, WinoGrande, HellaSwag and BoolQ. It does not evaluate packed inference. Set `calc_acc=false` for perplexity only, or `calc_original_ppl=false calc_original_acc=false` to skip repeated original-model baselines.

The run directory contains `metrics.json` (evaluation results, device, PyTorch and CUDA versions), `quantization_statistics.json` (per-layer statistics), and Hydra's configuration, overrides and log.

## Results

See [scoring and provenance](../README.md#scoring-and-provenance) for the lm-eval key used for each task and the available revision information.

All runs used an NVIDIA B200, OneComp 1.5.0, PyTorch 2.11.0+cu130 and CUDA 13.0. Original rows use the unquantized model; GPTQ rows use dequantized weights. Accuracy Avg. is the arithmetic mean of the six task scores before rounding. Quant time is the sum of per-layer quantization times for one setting. The phase elapsed times below come from `Runner.run()` and exclude subsequent evaluation; their sum is not wall time for parallel runs.

### Meta-Llama-3-8B

| Quantizer | PPL | ARC-c | ARC-e | PIQA | WinoGrande | HellaSwag | BoolQ | Accuracy Avg. | Quant time (s) |
|---|---|---|---|---|---|---|---|---|---|
| - (Original) | 6.14 | 0.5384 | 0.7757 | 0.8058 | 0.7332 | 0.7921 | 0.8199 | 0.7442 | - |
| `GPTQ_4bit_gs128` | 6.64 | 0.5094 | 0.7643 | 0.7954 | 0.7238 | 0.7818 | 0.8119 | 0.7311 | 287.1 |
| `GPTQ_4bit_perchannel` | 7.67 | 0.5102 | 0.7614 | 0.7824 | 0.7198 | 0.7628 | 0.8009 | 0.7229 | 280.8 |
| `GPTQ_3bit_gs128` | 8.91 | 0.4334 | 0.6835 | 0.7688 | 0.7119 | 0.7253 | 0.7789 | 0.6836 | 314.7 |
| `GPTQ_3bit_perchannel` | 20.56 | 0.2901 | 0.4343 | 0.6861 | 0.6180 | 0.5840 | 0.6119 | 0.5374 | 278.9 |

Quantization phase elapsed time: 14434.49 s (~4h 0m) across four runs. In table order: 3579.11, 3511.32, 3727.57 and 3616.49 s.

### Qwen3-8B

| Quantizer | PPL | ARC-c | ARC-e | PIQA | WinoGrande | HellaSwag | BoolQ | Accuracy Avg. | Quant time (s) |
|---|---|---|---|---|---|---|---|---|---|
| - (Original) | 9.73 | 0.5640 | 0.8093 | 0.7758 | 0.6772 | 0.7489 | 0.8664 | 0.7403 | - |
| `GPTQ_4bit_gs128` | 10.20 | 0.5495 | 0.7811 | 0.7699 | 0.6725 | 0.7333 | 0.8624 | 0.7281 | 287.2 |
| `GPTQ_4bit_perchannel` | 10.73 | 0.5043 | 0.7597 | 0.7671 | 0.6914 | 0.7198 | 0.8572 | 0.7166 | 293.0 |
| `GPTQ_3bit_gs128` | 12.13 | 0.4932 | 0.7374 | 0.7497 | 0.6385 | 0.6891 | 0.8248 | 0.6888 | 284.3 |
| `GPTQ_3bit_perchannel` | 19.29 | 0.3737 | 0.6204 | 0.7144 | 0.6314 | 0.6087 | 0.7682 | 0.6195 | 263.7 |

Quantization phase elapsed time: 15274.24 s (~4h 14m) across four runs. In table order: 4062.68, 4038.53, 3605.11 and 3567.92 s.