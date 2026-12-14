# QEP + JointQ

This benchmark runs symmetric JointQ with `Runner(qep=True)`. Run each setting below once for Llama-3-8B and once for Qwen3-8B (eight runs). Each invocation quantizes one model at one setting.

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

- **Quantization:** BF16 model, symmetric JointQ, `actorder=False`, `calc_quant_error=False`. Use `group_size=null` for per-channel quantization. With `group_size=128`, each target layer's input width must be divisible by 128.
- **QEP:** Architecture-aware (`qep.general=false`) with FP64 input statistics, `percdamp=0.01` and `perccorr=0.5`. The `mlp.down_proj` weights are quantized without QEP correction.
- **JointQ initialization:** JointQ optimizes QEP-corrected weights using a GPTQ initial solution with matching bit width, grouping and symmetry. Both `regularization_lambda` and `regularization_retry_lambda` are `None`; QEP damping remains enabled.
- **Calibration:** C4, 1,024 samples of 2,048 tokens, `drop_rand`, seed 0. Document shuffling and chunked calibration are disabled.

For comparison with [QEP + GPTQ](../gptq/README.md), use the same GPU type, software versions, model revision, dataset snapshots, calibration, QEP and evaluation settings. For other architectures, check support before switching both methods to `qep.general=true`.

## Evaluation and outputs

By default, the benchmark evaluates the original and dequantized models on WikiText-2 test perplexity and zero-shot accuracy for ARC-Easy, ARC-Challenge, PIQA, WinoGrande, HellaSwag and BoolQ. It does not evaluate packed inference. Set `calc_acc=false` for perplexity only, or `calc_original_ppl=false calc_original_acc=false` to skip repeated original-model baselines.

The run directory contains `metrics.json` (evaluation results, device, PyTorch and CUDA versions), `quantization_statistics.json` (per-layer statistics), and Hydra's configuration, overrides and log.

## Results

See [scoring and provenance](../README.md#scoring-and-provenance) for the lm-eval key used for each task and the available revision information.

All runs used an NVIDIA B200, OneComp 1.5.0, PyTorch 2.11.0+cu130 and CUDA 13.0. Original rows use the unquantized model; JointQ rows use dequantized weights. Accuracy Avg. is the arithmetic mean of the six task scores before rounding. Quant time is the sum of per-layer quantization times for one setting. The phase elapsed times below come from `Runner.run()` and exclude subsequent evaluation; their sum is not wall time for parallel runs.

### Meta-Llama-3-8B

| Quantizer | PPL | ARC-c | ARC-e | PIQA | WinoGrande | HellaSwag | BoolQ | Accuracy Avg. | Quant time (s) |
|---|---|---|---|---|---|---|---|---|---|
| - (Original) | 6.14 | 0.5384 | 0.7757 | 0.8058 | 0.7332 | 0.7921 | 0.8199 | 0.7442 | - |
| `JointQ` (4-bit, g128) | 6.56 | 0.5290 | 0.7832 | 0.7982 | 0.7293 | 0.7778 | 0.8110 | 0.7381 | 1039.4 |
| `JointQ` (4-bit, per-channel) | 7.46 | 0.5077 | 0.7719 | 0.7889 | 0.7111 | 0.7626 | 0.8113 | 0.7256 | 852.9 |
| `JointQ` (3-bit, g128) | 8.59 | 0.4650 | 0.7302 | 0.7835 | 0.7017 | 0.7218 | 0.7563 | 0.6931 | 1088.8 |
| `JointQ` (3-bit, per-channel) | 28.07 | 0.3328 | 0.5522 | 0.7236 | 0.6448 | 0.5960 | 0.7260 | 0.5959 | 1122.2 |

Quantization phase elapsed time: 20413.07 s (~5h 40m) across four runs. In table order: 5301.00, 4933.60, 5070.89 and 5107.58 s.

### Qwen3-8B

| Quantizer | PPL | ARC-c | ARC-e | PIQA | WinoGrande | HellaSwag | BoolQ | Accuracy Avg. | Quant time (s) |
|---|---|---|---|---|---|---|---|---|---|
| - (Original) | 9.73 | 0.5640 | 0.8093 | 0.7758 | 0.6772 | 0.7489 | 0.8664 | 0.7403 | - |
| `JointQ` (4-bit, g128) | 10.18 | 0.5427 | 0.7866 | 0.7661 | 0.6788 | 0.7344 | 0.8636 | 0.7287 | 1943.8 |
| `JointQ` (4-bit, per-channel) | 11.46 | 0.5282 | 0.7790 | 0.7655 | 0.6969 | 0.7064 | 0.8554 | 0.7219 | 1288.2 |
| `JointQ` (3-bit, g128) | 12.76 | 0.5017 | 0.7458 | 0.7519 | 0.6582 | 0.6766 | 0.8468 | 0.6968 | 1766.7 |
| `JointQ` (3-bit, per-channel) | 33.70 | 0.4087 | 0.6667 | 0.7165 | 0.6448 | 0.5771 | 0.7972 | 0.6352 | 1418.9 |

Quantization phase elapsed time: 23297.53 s (~6h 28m) across four runs. In table order: 6089.45, 5546.63, 6067.33 and 5594.12 s.