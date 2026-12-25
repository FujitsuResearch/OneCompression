# Fujitsu One Compression

**Open-source Python library for post-training quantization of Large Language Models**

<p align="center">
  <img src="assets/onecomp.gif" alt="OneComp" />
</p>

---

Fujitsu One Compression (OneComp) is an open-source Python library for post-training quantization of Large Language Models (LLMs).
It implements state-of-the-art quantization algorithms including GPTQ, DBF, MDBF, RTN, and the
research methods **Quantization Error Propagation (QEP)** and
**Layer-Projected Coordinate Descent (LPCD)**.

## Just one line.

```bash
onecomp <generative AI>
```

**That's all you need.** OneComp detects your GPU VRAM, picks the best bit-width per layer, quantizes with error propagation, evaluates, and saves — fully automatic.

=== "CLI"

    ```bash
    onecomp meta-llama/Llama-2-7b-hf
    ```

=== "Python"

    ```python
    from onecomp import Runner

    Runner.auto_run(model_id="meta-llama/Llama-2-7b-hf")
    ```

For full control over each step, see the [step-by-step workflow](user-guide/basic-usage.md#detailed-workflow).

## Key Features

- **Quantization Error Propagation (QEP)** -- A post-training quantization method that corrects quantization errors by propagating them to subsequent layers, improving the accuracy of quantized LLMs. See [Arai & Ichikawa, NeurIPS 2025](https://openreview.net/forum?id=a3l3K9khbL) for details.
- **Layer-Projected Coordinate Descent (LPCD)** -- A unified Post Training Quantization (PTQ) framework that extends layer-wise quantization to arbitrary submodules by optimising relaxed objectives and projecting the solutions with layer-wise quantizers. See [Ichikawa et al., 2025](https://arxiv.org/abs/2512.01546) for details.
- **vLLM Integration** -- Serve OneComp-quantized models with [vLLM](https://docs.vllm.ai/): GPTQ, JointQ, and RTN models use vLLM's built-in GPTQ plugin, while DBF and Mixed-GPTQ models are served via OneComp's own plugins. Pair with [Open WebUI](https://github.com/open-webui/open-webui) for a ChatGPT-like chat experience on your local machine. See the [setup guide](user-guide/vllm-inference.md#3-chat-with-open-webui-optional).
- **Evaluation harness (`onecomp-eval`)** -- After quantization, benchmark served models with MT-Bench (default: English) and optional throughput metrics via a single vLLM server. See [Evaluation](user-guide/evaluation.md).
- **AutoBit** -- Mixed-precision quantization with ILP-based bitwidth assignment. Automatically estimates the target bitwidth from available VRAM and assigns per-layer bitwidths to minimize quantization error under the memory budget.
- **JointQ** -- Joint quantization method that optimizes weight assignments and scale parameters simultaneously for improved quantization accuracy. Supports group-wise quantization (e.g., 4-bit, groupsize=128). See [Kimura & Ichikawa, 2026](https://arxiv.org/abs/2611.20384) for details.
- **MDBF (Multi-Envelope Double Binary Factorization)** -- A binary factorization quantizer that approximates each weight matrix as a sum of multi-path sign matrices with multi-scale FP16 envelopes, generalizing DBF and LittleBit for aggressive low-bit (sub-1-bit) compression. Supports ADMM/gradient refinement, activation-aware initialization, and a GemLite-accelerated 1-bit inference path. See [Ichikawa et al., 2025](https://arxiv.org/abs/2512.24545) for details and the [MDBF guide](algorithms/mdbf.md) for usage.
- **Block-wise PTQ** -- Post-quantization block-wise distillation that minimises intermediate-representation MSE against an FP16 teacher model at Transformer-block granularity. Includes greedy per-block optimisation (Phase 1) and cross-block sliding-window optimisation (Phase 2 CBQ). Supports GPTQ, DBF, and OneBit quantizers.
- **Global PTQ** -- Globally optimise GPTQ scales/zeros, DBF scaling factors, and MDBF amplitude parameters through KL distillation from a full-precision teacher. Supports optional MDBF binary-factor training with STE, single-device and distributed execution with DeepSpeed, and configurable teacher device placement. See the [Global PTQ guide](user-guide/post-process.md#global-ptq-parameter-optimisation).
- **MoE Router Fine-Tuning** -- Adapt routing decisions after expert quantization by training only router parameters with next-token prediction loss, while experts and other weights remain frozen. Results use the normal quantized-model save/load workflow. See the [router fine-tuning guide](user-guide/post-process.md#router-fine-tuning-for-quantized-moe-models).
- **LoRA SFT Post-Process** -- Fine-tune quantized models with LoRA adapters for accuracy recovery or domain-specific knowledge injection. Supports SFT loss, teacher distillation, and intermediate block alignment.
- **Rotation Preprocessing** -- SpinQuant/OstQuant-based rotation preprocessing that reduces quantization error by learning optimal rotation matrices before quantization. Rotation/scaling matrices are absorbed into model weights, with online Hadamard hooks automatically registered at load time. Supports Llama and Qwen3 architectures.
- **Web Dashboard (HPC)** -- A browser-based dashboard for launching quantization jobs, deploying models, and validating chat-based inference in HPC environments. See the [dashboard README](../dashboard/README.md).
- **GGUF Export & Hugging Face Hub Integration**: Convert models to the GGUF v3 format (F16) for llama.cpp/Ollama with a dependency-free built-in writer, generate model cards with quantization recipes and evaluation results, and push save directories to the Hugging Face Hub. Supports Llama (SentencePiece or Llama-3-style BPE) and Qwen2 (BPE) architectures, including multi-EOS stop-token mapping. See the [GGUF Export guide](user-guide/gguf-export.md).
- **OpenVINO Export** -- Export supported OneComp GPTQ 4-bit text-generation checkpoints to OpenVINO IR using an isolated, dependency-locked OpenVINO 2026.3.1 environment and conversion example. Checkpoint metadata is normalized in a temporary copy without modifying the source. See the [OpenVINO export guide](https://github.com/FujitsuResearch/OneCompression/blob/main/envs/openvino/README.md).
- **Addressable Recall Compaction (ARC)** -- Replace long tool outputs in an agent's history with compact references. The agent can search the original output in SQLite and retrieve exact lines without reloading the entire result. See the [ARC guide](user-guide/arc-compaction.md).
- **Reasoning Compression** -- Set a reasoning token budget per request or use a stopping policy to decide when the model should move from reasoning to its final answer. Disabled by default; see the [reasoning compression guide](user-guide/reasoning-compression.md) for Transformers and vLLM support.

## Supported Models

OneComp has been verified with the following model architectures.
Other Hugging Face-compatible models may work but are currently untested.

| # | Architecture | Verified Models | Status |
|---|-------------|-----------------|--------|
| 1 | Llama | TinyLlama, Llama-2, Llama-3 | :white_check_mark: Verified |
| 2 | Qwen3 | Qwen3-0.6B ~ 32B | :white_check_mark: Verified |
| 3 | Gemma | Gemma 2, Gemma 3, Gemma 4 | :white_check_mark: Verified |
| 4 | [GPT-OSS](user-guide/gptoss.md) | openai/gpt-oss-20b, gpt-oss-120b | :white_check_mark: Verified |
| 5 | Qwen3.6 | Qwen3.6-27B, Qwen3.6-35B-A3B | :white_check_mark: Verified |

!!! note
    Support for additional architectures is planned. Contributions and test reports are welcome.

## Quick Example

Quantize any Hugging Face model in a single line -- with QEP, GPTQ 4-bit quantization,
evaluation (perplexity + accuracy), and model saving all handled automatically:

=== "Python"

    ```python
    from onecomp import Runner

    Runner.auto_run(model_id="meta-llama/Llama-2-7b-hf")
    ```

=== "CLI"

    ```bash
    onecomp meta-llama/Llama-2-7b-hf
    ```

For full control over each step, see the [step-by-step workflow](user-guide/basic-usage.md#detailed-workflow).

## Getting Started

<div class="grid cards" markdown>

-   **Installation**

    Set up OneComp with pip or uv.

    [:octicons-arrow-right-24: Installation guide](getting-started/installation.md)

-   **Quick Start**

    Quantize your first LLM in minutes.

    [:octicons-arrow-right-24: Quick start guide](getting-started/quickstart.md)

-   **Tutorial Notebook**

    Learn interactively in Jupyter or Google Colab.

    [:octicons-arrow-right-24: Tutorial notebook](getting-started/tutorial-notebook.md)

-   **User Guide**

    Learn the full workflow: configure, quantize, evaluate, and save.

    [:octicons-arrow-right-24: Basic usage](user-guide/basic-usage.md)

-   **Algorithms**

    Understand the quantization algorithms, QEP, and LPCD.

    [:octicons-arrow-right-24: Algorithm overview](algorithms/overview.md)

</div>

## Citation

If you use OneComp in your research, please cite our paper:

[OneComp technical report](https://arxiv.org/abs/2603.28845):

```bibtex
@misc{ichikawa2026onecomponelinerevolutiongenerative,
      title={OneComp: One-Line Revolution for Generative AI Model Compression}, 
      author={Yuma Ichikawa and Keiji Kimura and Akihiro Yoshida and Yudai Fujimoto and Hiroki Tokura and Yamato Arai and Yoshiyuki Ishii and Yusei Kawakami and Genki Shikada and Achille Jacquemond and Yoshihiko Fujisawa and Katsuki Fujisawa and Takumi Honda and Akira Sakai},
      year={2026},
      eprint={2603.28845},
      archivePrefix={arXiv},
      primaryClass={cs.LG},
      url={https://arxiv.org/abs/2603.28845}, 
}
```

[QEP (Quantization Error Propagation)](https://openreview.net/forum?id=a3l3K9khbL):

```bibtex
@inproceedings{
arai2025quantization,
title={Quantization Error Propagation: Revisiting Layer-Wise Post-Training Quantization},
author={Yamato Arai and Yuma Ichikawa},
booktitle={The Thirty-ninth Annual Conference on Neural Information Processing Systems},
year={2025},
url={https://openreview.net/forum?id=a3l3K9khbL}
}
```

[LPCD (Layer-Projected Coordinate Descent)](https://arxiv.org/abs/2512.01546):

```bibtex
@article{ichikawa2025lpcd,
  title={LPCD: Unified Framework from Layer-Wise to Submodule Quantization},
  author={Yuma Ichikawa and Yudai Fujimoto and Akira Sakai},
  journal={arXiv preprint arXiv:2512.01546},
  year={2025},
  url={https://arxiv.org/abs/2512.01546}
}
```

[MDBF (Multi-Envelope Double Binary Factorization)](https://arxiv.org/abs/2512.24545):

```bibtex
@misc{ichikawa2025bitsmultienvelopedoublebinary,
      title={More Than Bits: Multi-Envelope Double Binary Factorization for Extreme Quantization}, 
      author={Yuma Ichikawa and Yoshihiko Fujisawa and Yudai Fujimoto and Akira Sakai and Katsuki Fujisawa},
      year={2025},
      eprint={2512.24545},
      archivePrefix={arXiv},
      primaryClass={cs.LG},
      url={https://arxiv.org/abs/2512.24545}, 
}
```

[JointQ (Joint Scale-and-Integer Quantization)](https://arxiv.org/abs/2611.20384):

```bibtex
@misc{kimura2026jointqjointscaleandintegerquantization,
    title={JointQ: Joint Scale-and-Integer Quantization for Large Language Models},
    author={Keiji Kimura and Yuma Ichikawa},
    year={2026},
    eprint={2611.20384},
    archivePrefix={arXiv},
    primaryClass={cs.LG},
    url={https://arxiv.org/abs/2611.20384},
}
```

[ARC (Addressable Recall Compaction)](https://arxiv.org/abs/2607.25066):

```bibtex
@misc{dang2026addressablerecallcompactionlong,
      title={Addressable Recall Compaction for Long Context-Window Control in AI Agents},
      author={Thang Dang and Yuma Ichikawa and Sakina Fatima and Koichi Shirahata},
      year={2026},
      eprint={2607.25066},
      archivePrefix={arXiv},
      primaryClass={cs.AI},
      url={https://arxiv.org/abs/2607.25066},
}
```

## License

OneComp's own code is released under the [MIT License](https://github.com/FujitsuResearch/OneCompression/blob/main/LICENSE.md).
See the [third-party notices](https://github.com/FujitsuResearch/OneCompression/blob/main/THIRD_PARTY_NOTICES.md)
for incorporated code and data.

The dependencies installed with OneComp are separate open-source software (OSS)
projects and are distributed under their respective licenses. Their licenses
may change when the dependencies are updated, so please check the license
terms of the installed versions as well.

Copyright 2025-2026 Fujitsu Ltd.
