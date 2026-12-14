# Post-Process

Post-quantization process classes for improving quantized model accuracy.

## Base Class

::: onecomp.post_process.PostQuantizationProcess
    options:
      show_source: false

## Global PTQ

::: onecomp.post_process.GlobalPTQ
    options:
      show_source: false

::: onecomp.post_process.GlobalPTQDistributed
    options:
      show_source: false

### Training Extensions

These public Lab contracts customize Global PTQ without depending on private
training engines or quantization adapters. See the
[training extension guide](../user-guide/post-process.md#public-training-extensions)
for callback ordering, snapshot ownership, and failure handling.

::: onecomp.post_process.TrainingExtension
    options:
      show_source: false

::: onecomp.post_process.TrainingContext
    options:
      show_source: false

::: onecomp.post_process.TrainingOutcome
    options:
      show_source: false

::: onecomp.post_process.TrainingPhase
    options:
      show_source: false

### Quantization Training State

`training_state_factory(default_state, module_states)` returns a
`QuantizationTrainingState`, usually a decorator delegating to `default_state`.
`module_states` is a tuple of `QuantizationModuleState` views; each exposes a
module name, the module, and a read-only mapping of public trainable values.
The mapping does not make the underlying tensors immutable. Values may be empty
before setup or for methods without exposed values; inspect the state's
`module_states` property after setup when needed.

::: onecomp.post_process.QuantizationTrainingState
    options:
      show_source: false

::: onecomp.post_process.QuantizationTrainingStateFactory
    options:
      show_source: false

::: onecomp.post_process.QuantizationModuleState
    options:
      show_source: false

## Block-wise PTQ

::: onecomp.post_process.BlockWisePTQ
    options:
      show_source: false

## Router Fine-Tuning

::: onecomp.post_process.RouterFineTuning
    options:
      show_source: false

## LoRA SFT

For the underlying adapter method, see [LoRA](https://arxiv.org/abs/2106.09685).
See the [LoRA SFT guide](../user-guide/post-process.md#lora-sft-accuracy-recovery) for usage.

::: onecomp.post_process.PostProcessLoraSFT
    options:
      show_source: false

## Convenience Variants

`PostProcessLoraTeacherSFT` and `PostProcessLoraTeacherOnlySFT` are pre-configured
variants of `PostProcessLoraSFT` with different default loss weights:

::: onecomp.post_process.PostProcessLoraTeacherSFT
    options:
      show_source: false
      show_bases: false
      members: false

::: onecomp.post_process.PostProcessLoraTeacherOnlySFT
    options:
      show_source: false
      show_bases: false
      members: false
