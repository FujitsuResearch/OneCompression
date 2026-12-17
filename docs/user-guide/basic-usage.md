# Basic Usage

This guide covers the core workflow of Fujitsu One Compression (OneComp): configure a model, select a quantizer, run quantization, and evaluate results.

## Quick Path: `Runner.auto_run()`

`auto_run` handles everything in one call -- VRAM-based bitwidth estimation,
AutoBit mixed-precision quantization with QEP, evaluation, and saving:

```python
from onecomp import Runner

runner = Runner.auto_run(model_id="meta-llama/Llama-2-7b-hf")
```

This automatically:

1. Loads the model and tokenizer
2. Estimates the target bitwidth from available VRAM
3. Quantizes with AutoBit (ILP-based mixed-precision) + QEP
4. Evaluates perplexity and zero-shot accuracy
5. Saves the quantized model to disk

The returned `runner` instance gives access to quantization results for further analysis.
See the [Quick Start](../getting-started/quickstart.md) for `auto_run` parameters, or use
the [CLI](cli.md) for command-line usage.

---

## Detailed Workflow

For full control over each component, use the manual configuration approach.

```
ModelConfig ──┐
              ├──► Runner.run() ──► Evaluate / Save
Quantizer ────┘
```

Every quantization session follows the same pattern:

1. Create a `ModelConfig` to specify which model to quantize
2. Create a `Quantizer` (e.g., `GPTQ`, `RTN`, `DBF`) with desired parameters
3. Pass both to a `Runner` and call `runner.run()`
4. Evaluate or save the result

## Step 1: Configure the Model

```python
from onecomp import ModelConfig

model_config = ModelConfig(
    model_id="meta-llama/Llama-2-7b-hf",
    device="cuda:0",
)
```

| Parameter  | Description                         | Default      |
|------------|-------------------------------------|--------------|
| `model_id` | Hugging Face Hub model ID          | —            |
| `path`     | Local path to a saved model         | —            |
| `dtype`    | Data type (`"float16"`, `"float32"`)| `"float16"`  |
| `device`   | Device (`"cpu"`, `"cuda"`, `"mps"`, `"auto"`)| `"auto"`     |
| `diffusion` | Use [masked diffusion calibration](../algorithms/gptq.md#masked-diffusion-models) | `False` |

You must provide either `model_id` or `path`.

!!! tip "macOS (Apple Silicon)"
    Use `device="mps"` for quantization on Mac. `Runner.auto_run` defaults to
    `cuda:0`; pass `device="mps"` and `total_vram_gb` explicitly. See the
    [macOS / MPS guide](mps.md).

## Step 2: Choose a Quantizer

```python
from onecomp import GPTQ

gptq = GPTQ(wbits=4, groupsize=128)
```

Available quantizers and their typical parameters:

| Quantizer          | Key Parameters                          | Calibration Required |
|--------------------|------------------------------------------|----------------------|
| `AutoBitQuantizer` | `quantizers`, `target_bit`, `assignment_strategy`, `enable_fused_groups` | Yes                  |
| `GPTQ`             | `wbits`, `groupsize`, `sym`              | Yes                  |
| `RTN`              | `wbits`, `groupsize`, `sym`              | No                   |
| `DBF`              | `target_bits`, `iters`                   | Yes                  |
| `MDBF`             | `target_bits`, `l`, `P`                  | Yes                  |
| `JointQ`           | `bits`, `group_size`                     | Yes                  |

All quantizers share common parameters:

| Parameter              | Description                                      | Default        |
|------------------------|--------------------------------------------------|----------------|
| `num_layers`           | Max layers to quantize (None = all)              | `None`         |
| `calc_quant_error`     | Calculate quantization error per layer           | `False`        |
| `exclude_layer_names`  | Layer names to skip (exact match)                | `["lm_head"]`  |
| `include_layer_keywords` | Only quantize layers matching keywords         | `None`         |

## Step 3: Run Quantization

```python
from onecomp import Runner, setup_logger

setup_logger()  # Optional: enable logging output

runner = Runner(model_config=model_config, quantizer=gptq)
runner.run()
```

## Step 4: Evaluate

### Perplexity

`calculate_perplexity()` returns a 3-tuple `(original, dequantized, quantized)`.
By default, only the quantized model is evaluated:

```python
_, _, quantized_ppl = runner.calculate_perplexity()
print(f"Quantized: {quantized_ppl:.2f}")

# To also evaluate the original model:
original_ppl, _, quantized_ppl = runner.calculate_perplexity(original_model=True)
print(f"Original:  {original_ppl:.2f}")
print(f"Quantized: {quantized_ppl:.2f}")
```

!!! note
    - Evaluating the original or dequantized model requires loading the full model on GPU.
    - Quantized-model evaluation (`quantized_model=True`) is supported only for quantizers
      that implement `create_quantized_model()` (**GPTQ**, **DBF**, **MDBF**, **AutoBitQuantizer**,
      **JointQ**, **RTN**, **OneBit**). For other quantizers, evaluation automatically falls
      back to the dequantized (FP16) model.

### Zero-shot Accuracy

```python
_, _, quantized_acc = runner.calculate_accuracy()
```

### Quantization Statistics

```python
runner.print_quantization_results()
runner.save_quantization_statistics("stats.json")
```

## Step 5: Save the Model

```python
# Save dequantized weights (FP16, compatible with any HF pipeline)
runner.save_dequantized_model("./output/dequantized")

# Save quantized model (packed weights, loadable via load_quantized_model)
runner.save_quantized_model("./output/quantized")
```

!!! note "Qwen3.6 save format"
    Qwen3.6 is quantized through its text-model layout. For confirmed
    downstream workflows that require the full Hugging Face wrapper layout,
    including vLLM serving and the current GGUF export workflow, save Qwen3.6
    checkpoints with `save_format="full_wrapper"`:

    `runner.save_quantized_model("./output/qwen36_quantized", save_format="full_wrapper")`

    The option is specific to Qwen3.6 and raises `RuntimeError` for other
    models. Leave `save_format` at its default (`"auto"`) for other
    architectures.

!!! note "vLLM serving is method-specific"
    `save_quantized_model()` produces a model loadable by the OneComp loader for any
    quantizer that supports saving (see the table below). vLLM serving is available for
    `gptq` checkpoints through vLLM's built-in GPTQ plugin and for `dbf` and
    `mixed_gptq` checkpoints through OneComp plugins. See [vLLM Inference](vllm-inference.md)
    for bit-width and model-specific restrictions.

!!! note "Quantizer feature support"
    `save_quantized_model()`, `create_quantized_model()`, and quantized-model PPL/ACC evaluation
    require the quantizer to implement `get_quant_config()` and `create_inference_layer()`.
    **GPTQ**, **DBF**, **MDBF**, **AutoBitQuantizer**, **JointQ**, **RTN**, and **OneBit** support these features.

    | Quantizer          | Save | Quantized PPL/ACC | `quant_method` | Fallback                  |
    |--------------------|:----:|:-----------------:|----------------|---------------------------|
    | `GPTQ`             | Yes  | Yes               | `gptq` / `mixed_gptq` | —                  |
    | `DBF`              | Yes  | Yes               | `dbf`          | —                         |
    | `MDBF`             | Yes  | Yes               | `mdbf`         | —                         |
    | `AutoBitQuantizer` | Yes  | Yes               | `mixed_gptq`   | —                         |
    | `JointQ`           | Yes  | Yes               | `gptq`         | —                         |
    | `RTN`              | Yes  | Yes               | `gptq`         | —                         |
    | `Onebit`           | Yes  | Yes               | `onebit`       | —                         |
    | `QUIP`             | —    | —                 | —              | Dequantized (FP16) model  |
    | `CQ`               | —    | —                 | —              | Dequantized (FP16) model  |
    | `ARB`              | —    | —                 | —              | Dequantized (FP16) model  |
    | `QBB`              | —    | —                 | —              | Dequantized (FP16) model  |

    Models saved with `quant_method="gptq"` (GPTQ uniform, JointQ, RTN), `mixed_gptq`, or
    `dbf` can be served with [vLLM](vllm-inference.md); `onebit` models are loadable only
    with `load_quantized_model()`.

    For unsupported quantizers:

    - **PPL/ACC evaluation**: automatically falls back to the dequantized (FP16) model. No error is raised.
    - **Saving**: use `save_dequantized_model()` (FP16) or `save_quantization_results()` instead.

## Masked Diffusion Models

For the opt-in masked diffusion workflow, configuration example, and current
limitations, see [GPTQ: Masked Diffusion Models](../algorithms/gptq.md#masked-diffusion-models).

## Enabling QEP

QEP adjusts weights before quantization to compensate for error propagation across layers.
Simply set `qep=True` on the Runner:

```python
runner = Runner(
    model_config=model_config,
    quantizer=gptq,
    qep=True,
)
runner.run()
```

See [QEP Algorithm](../algorithms/qep.md) for the theory behind QEP.
The original method is described in
[Arai & Ichikawa, NeurIPS 2025](https://openreview.net/forum?id=a3l3K9khbL).

## Enabling LPCD

LPCD refines quantization at the submodule level after moving beyond a purely
layer-wise objective. In OneComp, it is enabled through `Runner` together with
an `LPCDConfig`:

```python
from onecomp import LPCDConfig

lpcd_config = LPCDConfig(
    enable_residual=True,  # default and fastest mode
    perccorr=0.5,
    percdamp=0.01,
    device="cuda:0",
)

runner = Runner(
    model_config=model_config,
    quantizer=gptq,
    qep=True,
    lpcd=True,
    lpcd_config=lpcd_config,
)
runner.run()
```

!!! tip
    `LPCDConfig()` defaults to residual-only refinement (`enable_residual=True`),
    which is a good starting point. Enable `enable_qk`, `enable_vo`, and
    `enable_ud` for stronger but slower refinement.

See [LPCD](../algorithms/lpcd.md) for the algorithm details.
The original method is described in
[Ichikawa et al., 2025](https://arxiv.org/abs/2512.01546).
