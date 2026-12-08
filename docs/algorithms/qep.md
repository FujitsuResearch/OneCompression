# QEP (Quantization Error Propagation)

QEP is a meta-algorithm that improves any layer-wise quantization method by compensating for
the error that propagates from previously quantized layers to subsequent ones.

!!! abstract "Reference"
    Yamato Arai and Yuma Ichikawa, "Quantization Error Propagation: Revisiting Layer-Wise
    Post-Training Quantization," NeurIPS 2025.
    [OpenReview](https://openreview.net/forum?id=a3l3K9khbL) |
    [Original implementation](https://github.com/FujitsuResearch/qep)

## Motivation

Standard layer-wise PTQ quantizes each layer independently using the **original** input
activations. However, after quantizing layer \(l\), the input to layer \(l+1\) is no longer
the original activation -- it is the output of the quantized layer \(l\), which contains
quantization error. This accumulated error degrades quantization quality, especially at low
bit-widths.

## How QEP Works

QEP addresses this by adjusting the weights of each layer **before** quantization to account
for the activation error introduced by previously quantized layers.

For a layer with weight \(W\), original input activations \(X\), and quantized-model input
activations \(\hat{X}\):

1. Compute the activation difference: \(\Delta = X - \hat{X}\)
2. Compute the cross-term: \(\Delta^T \hat{X}\)
3. Solve for a weight correction \(\Delta W\) via the Hessian:

\[
\Delta W = \alpha \cdot (\Delta^T \hat{X}) \cdot H^{-1}
\]

where \(H = \hat{X}^T \hat{X}\) is the Hessian matrix and \(\alpha\) is the correction
strength (`perccorr`).

4. Quantize the adjusted weight \(W + \Delta W\) using the base quantizer (e.g., GPTQ).

## Two Implementations

OneComp provides two QEP implementations, controlled by the `QEPConfig.general` parameter:

### Architecture-aware (default, `general=False`)

- Exploits the structure of transformer blocks (e.g., QKV layers sharing the same input)
- Groups layers that share input activations for efficient Hessian computation
- Processes one transformer block at a time to minimize GPU memory usage
- **Recommended** for Llama-like architectures

### Generic (`general=True`)

- Architecture-independent implementation
- Captures input activations for each layer individually
- Works with any model architecture
- Higher memory consumption and more forward passes

## Usage

### Basic QEP

```python
from onecomp import ModelConfig, Runner, GPTQ

model_config = ModelConfig(model_id="meta-llama/Llama-2-7b-hf", device="cuda:0")
gptq = GPTQ(wbits=3)

runner = Runner(
    model_config=model_config,
    quantizer=gptq,
    qep=True,
)
runner.run()
```

### Custom QEP Configuration

```python
from onecomp import QEPConfig

qep_config = QEPConfig(
    general=False,              # Architecture-aware (default)
    percdamp=0.01,              # Hessian damping
    perccorr=0.5,               # Correction strength
    exclude_layer_keywords=["mlp.down_proj"],
)

runner = Runner(
    model_config=model_config,
    quantizer=gptq,
    qep=True,
    qep_config=qep_config,
)
runner.run()
```

### Generic QEP (for non-Llama architectures)

```python
qep_config = QEPConfig(general=True)

runner = Runner(
    model_config=model_config,
    quantizer=gptq,
    qep=True,
    qep_config=qep_config,
)
runner.run()
```

### JointQ

JointQ supports both QEP implementations. QEP first corrects the layer weights;
JointQ then uses those corrected weights as its optimization target, not the
original, uncorrected weights.

```python
from onecomp.quantizer.jointq import JointQ

jointq = JointQ(
    bits=4,
    group_size=128,
    regularization_lambda=None,
    regularization_retry_lambda=None,
)

runner = Runner(
    model_config=model_config,
    quantizer=jointq,
    qep=True,
)
runner.run()
```

The input statistics supplied to JointQ are computed from the partially quantized
model's activations. They do not include QEP's damping or JointQ's regularization;
JointQ applies its configured regularization internally. QEP's damping is used
only to solve for the weight correction. Architecture-aware QEP computes the
statistics in FP64 when JointQ is a candidate, which increases statistics memory
and can increase computation time compared with FP32-only quantizers.

!!! warning "JointQ regularization with QEP is under research"
    Using JointQ regularization with QEP remains available, but its effect on
    quantization quality is under research. The regularization term penalizes
    deviation from the QEP-corrected weights, not the original model weights;
    this changes the objective and is not necessarily the desired constraint
    when compensating for propagated errors.

    For QEP runs, we recommend disabling JointQ regularization, including the
    automatic regularization retry: set both `regularization_lambda=None` and
    `regularization_retry_lambda=None`, and leave `regularization_lambda_by_layer`
    unset. Setting only `regularization_lambda=None` is insufficient because
    the retry is enabled by default. Apply this recommendation to JointQ
    candidates inside AutoBit as well. This does not disable QEP's numerical
    damping (`QEPConfig.percdamp`), which serves a separate purpose.

    Runner logs one warning during settings validation if a JointQ quantizer
    or AutoBit candidate enables regularization or an automatic retry. This
    includes the default retry setting, even if a retry never occurs. Runner
    does not change the settings or stop quantization.

The `Runner(qep=True)` workflow described here is separate from
`Runner.quantize_with_jointq_error_propagation()`, which uses JointQ-specific
re-optimization after the initial quantization.

### AutoBit with JointQ Candidates

AutoBit can allocate different JointQ bit widths across layers while applying
QEP. The following example uses 2-bit and 4-bit JointQ candidates. Disable
fused-layer constraints, which currently require GPTQ candidates:

```python
from onecomp.quantizer.autobit import AutoBitQuantizer
from onecomp.quantizer.jointq import JointQ

autobit = AutoBitQuantizer(
    quantizers=[
        JointQ(bits=bits, regularization_lambda=None, regularization_retry_lambda=None)
        for bits in (2, 4)
    ],
    target_bit=3.0,
    enable_fused_groups=False,
)

runner = Runner(
    model_config=model_config,
    quantizer=autobit,
    qep=True,
)
runner.run()
```

All candidates must support QEP. This does not add support for mixed-precision
vLLM export with JointQ candidates. QEP still cannot be combined with
`CalibrationConfig.batch_size` (chunked calibration).

For architecture-aware QEP on MoE models, expert layers retain the existing
no-weight-correction policy because routing can select different tokens in the
original and partially quantized models. Observed experts can be quantized with
JointQ; unobserved experts are skipped with a warning for JointQ and AutoBit
configurations with JointQ assignments. The existing RTN fallback for GPTQ-only
quantizers is unchanged.

## Parameters

| Parameter                 | Type        | Description                                      | Default              |
|---------------------------|-------------|--------------------------------------------------|----------------------|
| `general`                 | `bool`      | Use generic (architecture-independent) QEP       | `False`              |
| `percdamp`                | `float`     | Damping percentage for Hessian regularization     | `0.01`               |
| `perccorr`                | `float`     | Correction strength (0 = no correction, 1 = full)| `0.5`                |
| `device`                  | `str`       | GPU device for QEP computation                    | `None`           |
| `exclude_layer_keywords`  | `list[str]` | Layer keywords excluded from error propagation    | `["mlp.down_proj"]`  |

!!! note
    The default `exclude_layer_keywords` is designed for Llama-like architectures. You may need
    to adjust this for other model families.
