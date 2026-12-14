"""
Tests for GlobalPTQDistributed (Trainer-based global PTQ).

Unit tests run on synthetic tensors (no GPU required).
Integration tests require a CUDA device and download TinyLlama from HF.

Copyright 2025-2026 Fujitsu Ltd.

Authors: Yoshiyuki Ishii

Usage:
    # Unit tests only (fast, CPU):
    pytest tests/onecomp/post_process/test_global_ptq_distributed.py -v -k "not slow"

    # Full suite (needs CUDA + HF access):
    pytest tests/onecomp/post_process/test_global_ptq_distributed.py -v -s --log-cli-level=INFO
"""

import gc
import os
from types import SimpleNamespace

# Restrict to single GPU to prevent Trainer from using DataParallel,
# which is incompatible with custom nn.Parameter attributes on
# quantization modules (GPTQLinear._opt_scales, etc.).
# Multi-GPU tests are in test_global_ptq_distributed_multigpu.py.
_visible = os.environ.get("CUDA_VISIBLE_DEVICES", "0")
os.environ["CUDA_VISIBLE_DEVICES"] = _visible.split(",")[0]

import pytest
import torch
import torch.nn as nn

from tests.onecomp.fixtures.quant_config import valid_quant_config

# ---------------------------------------------------------------------------
# Unit tests — compute_ntp_loss
# ---------------------------------------------------------------------------


class TestComputeNtpLoss:
    """Tests for compute_ntp_loss."""

    def test_gradient_flows(self):
        from onecomp.post_process._global_ptq.losses import compute_ntp_loss

        logits = torch.randn(2, 10, 100, requires_grad=True)
        input_ids = torch.randint(0, 100, (2, 10))
        loss = compute_ntp_loss(logits, input_ids)
        loss.backward()
        assert logits.grad is not None
        assert not torch.all(logits.grad == 0)

    def test_shift_is_correct(self):
        """Position t predicts token at t+1."""
        from onecomp.post_process._global_ptq.losses import compute_ntp_loss

        vocab = 10
        logits = torch.zeros(1, 3, vocab)
        input_ids = torch.tensor([[5, 7, 2]])
        logits[0, 0, 7] = 100.0
        logits[0, 1, 2] = 100.0
        loss = compute_ntp_loss(logits, input_ids)
        assert loss.item() < 0.01, "Perfect predictions should give near-zero loss"

    def test_no_nan_with_float16_inputs(self):
        from onecomp.post_process._global_ptq.losses import compute_ntp_loss

        logits = torch.randn(1, 8, 50, dtype=torch.float16)
        input_ids = torch.randint(0, 50, (1, 8))
        loss = compute_ntp_loss(logits, input_ids)
        assert not torch.isnan(loss), "Loss should not be NaN with fp16 input"
        assert not torch.isinf(loss), "Loss should not be Inf with fp16 input"

    def test_positive_loss(self):
        from onecomp.post_process._global_ptq.losses import compute_ntp_loss

        logits = torch.randn(2, 16, 200)
        input_ids = torch.randint(0, 200, (2, 16))
        loss = compute_ntp_loss(logits, input_ids)
        assert loss.item() > 0, "Random predictions should give positive loss"


# ---------------------------------------------------------------------------
# Unit tests — _KDDataset
# ---------------------------------------------------------------------------


class TestKDDataset:
    """Tests for _KDDataset."""

    def test_len(self):
        from onecomp.post_process._global_ptq.trainer import _KDDataset

        ds = _KDDataset(torch.randint(0, 100, (8, 32)))
        assert len(ds) == 8

    def test_getitem_returns_dict(self):
        from onecomp.post_process._global_ptq.trainer import _KDDataset

        ds = _KDDataset(torch.randint(0, 100, (4, 16)))
        item = ds[0]
        assert isinstance(item, dict)
        assert "input_ids" in item
        assert len(item["input_ids"]) == 16

    def test_values_match_input(self):
        from onecomp.post_process._global_ptq.trainer import _KDDataset

        input_ids = torch.tensor([[10, 20, 30], [40, 50, 60]])
        ds = _KDDataset(input_ids)
        assert ds[0]["input_ids"] == [10, 20, 30]
        assert ds[1]["input_ids"] == [40, 50, 60]


class TestGlobalPTQTrainerEvaluation:
    """Regression tests for inference-path evaluation and rollback."""

    def test_pretraining_evaluation_does_not_initialize_trainer_backend(self, monkeypatch):
        from transformers import Trainer

        from onecomp.post_process._global_ptq.trainer import _GlobalPTQTrainer
        from onecomp.post_process._global_ptq.training_state import (
            _QuantizationTrainingState,
        )

        model = nn.Linear(2, 2)
        dataset = [
            {"input_ids": torch.tensor([1, 2])},
            {"input_ids": torch.tensor([3, 4])},
        ]
        trainer = object.__new__(_GlobalPTQTrainer)
        trainer.model = model
        trainer.eval_dataset = dataset
        trainer.args = SimpleNamespace(eval_batch_size=1)
        trainer.data_collator = lambda items: {
            "input_ids": torch.stack([item["input_ids"] for item in items])
        }
        trainer.training_context = SimpleNamespace(device=torch.device("cpu"))
        trainer.quantization_state = _QuantizationTrainingState("gptq", [], {})
        trainer.training_extensions = ()
        trainer.compute_loss = lambda _model, inputs: inputs["input_ids"].float().mean()
        monkeypatch.setattr(
            Trainer,
            "evaluate",
            lambda *_args, **_kwargs: pytest.fail("Trainer backend must not be initialized"),
        )

        result = trainer.evaluate_before_training()

        assert result == {"eval_loss": 2.5}
        assert model.training

    def test_extensions_wrap_evaluation_in_declaration_order(self, monkeypatch):
        from transformers import Trainer

        from onecomp.post_process._global_ptq.trainer import _GlobalPTQTrainer
        from onecomp.post_process._global_ptq.training_state import (
            _QuantizationTrainingState,
        )
        from onecomp.post_process.training_extension import TrainingExtension

        events = []

        class _Extension(TrainingExtension):
            def __init__(self, name):
                self.name = name

            def prepare_evaluation(self, context):
                events.append(f"prepare:{self.name}")

            def resume_training(self, context):
                events.append(f"resume:{self.name}")

        monkeypatch.setattr(Trainer, "evaluate", lambda *_args, **_kwargs: {"eval_loss": 1.0})
        trainer = object.__new__(_GlobalPTQTrainer)
        trainer.quantization_state = _QuantizationTrainingState("gptq", [], {})
        trainer.training_context = object()
        trainer.training_extensions = (_Extension("first"), _Extension("second"))

        assert trainer.evaluate() == {"eval_loss": 1.0}
        assert events == ["prepare:first", "prepare:second", "resume:second", "resume:first"]

    def test_evaluation_materializes_dbf_inference_state(self):
        from onecomp.post_process._global_ptq.trainer import _GlobalPTQTrainer

        events = []
        trainer = object.__new__(_GlobalPTQTrainer)
        trainer.quantization_state = SimpleNamespace(
            prepare_evaluation=lambda **kwargs: events.append(("prepare", kwargs)),
            resume_training=lambda: events.append(("resume", {})),
        )
        trainer.training_context = object()
        trainer.training_extensions = ()

        prepared_extensions = trainer._prepare_evaluation_state()
        trainer._resume_training_state(prepared_extensions)

        assert events == [
            ("prepare", {"materialize_dbf": True}),
            ("resume", {}),
        ]

    def test_final_evaluation_state_remains_prepared_until_resumed(self, monkeypatch):
        from transformers import Trainer

        from onecomp.post_process._global_ptq.trainer import _GlobalPTQTrainer
        from onecomp.post_process.training_extension import TrainingExtension

        parameter = nn.Parameter(torch.tensor([1.0]))

        class _EvaluationWeights(TrainingExtension):
            def prepare_evaluation(self, context):
                self.backup = parameter.detach().clone()
                parameter.data.fill_(2.0)

            def resume_training(self, context):
                parameter.data.copy_(self.backup)

        monkeypatch.setattr(
            Trainer,
            "evaluate",
            lambda *_args, **_kwargs: {
                "eval_loss": float(parameter.detach().item()),
            },
        )
        trainer = object.__new__(_GlobalPTQTrainer)
        trainer.quantization_state = SimpleNamespace(
            prepare_evaluation=lambda **_kwargs: None,
            resume_training=lambda: None,
        )
        trainer.training_context = object()
        trainer.training_extensions = (_EvaluationWeights(),)

        result, prepared_extensions = trainer.evaluate_with_prepared_state()

        assert result == {"eval_loss": 2.0}
        assert parameter.item() == 2.0
        trainer._resume_training_state(prepared_extensions)
        assert parameter.item() == 1.0

    def test_extension_prepare_failure_restores_training_state(self):
        from onecomp.post_process._global_ptq.trainer import _GlobalPTQTrainer
        from onecomp.post_process._global_ptq.training_state import (
            _QuantizationTrainingState,
        )
        from onecomp.post_process.training_extension import TrainingExtension

        events = []

        class _Extension(TrainingExtension):
            def __init__(self, name, fail=False):
                self.name = name
                self.fail = fail

            def prepare_evaluation(self, context):
                events.append(f"prepare:{self.name}")
                if self.fail:
                    raise RuntimeError("prepare failed")

            def resume_training(self, context):
                events.append(f"resume:{self.name}")

        trainer = object.__new__(_GlobalPTQTrainer)
        trainer.quantization_state = _QuantizationTrainingState("gptq", [], {})
        trainer.training_context = object()
        trainer.training_extensions = (_Extension("first"), _Extension("second", fail=True))

        with pytest.raises(RuntimeError, match="prepare failed"):
            trainer._prepare_evaluation_state()

        assert events == ["prepare:first", "prepare:second", "resume:second", "resume:first"]

    def test_mdbf_evaluate_uses_original_forward(self, monkeypatch):
        from transformers import Trainer

        from onecomp.post_process._global_ptq.mdbf_adapter import (
            find_mdbf_modules,
            setup_mdbf_differentiable,
        )
        from onecomp.post_process._global_ptq.trainer import _GlobalPTQTrainer
        from onecomp.post_process._global_ptq.training_state import (
            _QuantizationTrainingState,
        )
        from tests.onecomp.post_process.test_global_ptq_mdbf_adapter import _make_model

        model = _make_model()
        modules = find_mdbf_modules(model)
        original_forwards, _amplitudes, _binary = setup_mdbf_differentiable(modules)
        layer = modules[0][1]

        def fake_evaluate(_trainer, *_args, **_kwargs):
            assert layer.forward == original_forwards["layer"]
            assert hasattr(layer.paths[0], "_opt_A_amp")
            return {"eval_loss": 1.0}

        monkeypatch.setattr(Trainer, "evaluate", fake_evaluate)
        trainer = object.__new__(_GlobalPTQTrainer)
        trainer.quantization_state = _QuantizationTrainingState(
            "mdbf",
            modules,
            original_forwards,
        )
        trainer.training_context = object()
        trainer.training_extensions = ()

        assert trainer.evaluate() == {"eval_loss": 1.0}
        assert layer.forward != original_forwards["layer"]
        assert hasattr(layer.paths[0], "_opt_A_amp")

    @pytest.mark.parametrize(
        "baseline_loss,final_loss,expected",
        [(1.0, 2.0, True), (1.0, 0.5, False), (1.0, float("nan"), True)],
    )
    def test_rollback_compares_final_loss_with_baseline(self, baseline_loss, final_loss, expected):
        from onecomp.post_process.global_ptq_distributed import _should_rollback

        assert _should_rollback(baseline_loss, final_loss) is expected


class TestTrainingExtension:
    """Tests for the public training customisation contract."""

    def test_epoch_start_is_forwarded_in_declaration_order(self):
        from onecomp.post_process._global_ptq.trainer import (
            _TrainingExtensionCallback,
        )
        from onecomp.post_process.training_extension import TrainingExtension

        events = []

        class _Extension(TrainingExtension):
            def __init__(self, name):
                self.name = name

            def on_epoch_start(self, context, epoch, total_epochs):
                events.append((self.name, context, epoch, total_epochs))

            def after_optimizer_step(self, context, optimizer):
                events.append((self.name, context, optimizer))

        context = object()
        callback = _TrainingExtensionCallback(
            context,
            (_Extension("first"), _Extension("second")),
        )
        control = object()
        optimizer = object()

        result = callback.on_epoch_begin(
            SimpleNamespace(num_train_epochs=2.5),
            SimpleNamespace(epoch=1.25),
            control,
        )
        optimizer_result = callback.on_optimizer_step(
            SimpleNamespace(),
            SimpleNamespace(),
            control,
            optimizer=optimizer,
        )

        assert result is control
        assert optimizer_result is control
        assert events == [
            ("first", context, 1, 3),
            ("second", context, 1, 3),
            ("first", context, optimizer),
            ("second", context, optimizer),
        ]

    def test_additional_loss_is_added(self):
        from onecomp.post_process._global_ptq.trainer import _GlobalPTQTrainer
        from onecomp.post_process.training_extension import (
            TrainingContext,
            TrainingExtension,
            TrainingPhase,
        )

        class _Model(nn.Module):
            def forward(self, input_ids):
                logits = input_ids.float().unsqueeze(-1).repeat(1, 1, 3)
                return (logits,)

        class _Extension(TrainingExtension):
            def additional_loss(self, context, phase, inputs, student_logits):
                assert context.model is model
                assert phase is TrainingPhase.TRAIN
                assert inputs["input_ids"].shape == student_logits.shape[:2]
                return student_logits.new_tensor(2.0)

        model = _Model()
        trainer = object.__new__(_GlobalPTQTrainer)
        trainer.teacher_model = None
        trainer.teacher_device = None
        trainer.w_distill = 0.0
        trainer.w_ntp = 0.0
        trainer.training_context = TrainingContext(
            model,
            "gptq",
            torch.device("cpu"),
            global_rank=0,
            local_rank=0,
            world_size=1,
        )
        trainer.training_extensions = (_Extension(),)

        model.train()
        loss = trainer.compute_loss(model, {"input_ids": torch.ones(1, 4, dtype=torch.long)})
        assert loss.item() == pytest.approx(2.0)

    def test_additional_loss_is_excluded_from_evaluation(self):
        from onecomp.post_process._global_ptq.trainer import _GlobalPTQTrainer
        from onecomp.post_process.training_extension import TrainingContext, TrainingExtension

        class _Model(nn.Module):
            def forward(self, input_ids):
                logits = input_ids.float().unsqueeze(-1).repeat(1, 1, 3)
                return (logits,)

        class _Extension(TrainingExtension):
            def additional_loss(self, *_args):
                raise AssertionError("evaluation must not invoke additional_loss")

        model = _Model()
        trainer = object.__new__(_GlobalPTQTrainer)
        trainer.teacher_model = None
        trainer.teacher_device = None
        trainer.w_distill = 0.0
        trainer.w_ntp = 0.0
        trainer.training_context = TrainingContext(
            model,
            "gptq",
            torch.device("cpu"),
            global_rank=0,
            local_rank=0,
            world_size=1,
        )
        trainer.training_extensions = (_Extension(),)

        model.eval()
        loss = trainer.compute_loss(model, {"input_ids": torch.ones(1, 4, dtype=torch.long)})
        assert loss.item() == pytest.approx(0.0)

    def test_default_extension_is_none_and_not_persisted(self):
        from onecomp.post_process.global_ptq_distributed import GlobalPTQDistributed

        process = GlobalPTQDistributed()
        assert process.training_extension is None
        assert "training_extension" not in process.build_metadata()["config"]

    def test_cleanup_error_is_suppressed_after_training_failure(self, caplog):
        from onecomp.post_process.global_ptq_distributed import _cleanup_training_extension
        from onecomp.post_process.training_extension import (
            TrainingContext,
            TrainingExtension,
            TrainingOutcome,
        )

        class _FailingExtension(TrainingExtension):
            def cleanup(self, context, outcome):
                raise RuntimeError("cleanup failed")

        context = TrainingContext(
            nn.Linear(1, 1),
            "gptq",
            torch.device("cpu"),
            global_rank=0,
            local_rank=0,
            world_size=1,
        )
        _cleanup_training_extension(_FailingExtension(), context, TrainingOutcome.FAILED)

        assert "cleanup failed after training failure" in caplog.text

    def test_cleanup_error_is_raised_after_successful_training(self):
        from onecomp.post_process.global_ptq_distributed import _cleanup_training_extension
        from onecomp.post_process.training_extension import (
            TrainingContext,
            TrainingExtension,
            TrainingOutcome,
        )

        class _FailingExtension(TrainingExtension):
            def cleanup(self, context, outcome):
                raise RuntimeError("cleanup failed")

        context = TrainingContext(
            nn.Linear(1, 1),
            "gptq",
            torch.device("cpu"),
            global_rank=0,
            local_rank=0,
            world_size=1,
        )
        error = _cleanup_training_extension(
            _FailingExtension(), context, TrainingOutcome.COMMITTED
        )

        assert isinstance(error, RuntimeError)
        assert str(error) == "cleanup failed"

    def test_commit_failure_rolls_back_and_completes_cleanup(self, monkeypatch, tmp_path):
        from onecomp import calibration
        from onecomp.post_process._global_ptq import gptq_adapter, helpers, trainer
        from onecomp.post_process.global_ptq_distributed import GlobalPTQDistributed

        events = []

        class _Trainer:
            def __init__(self, **_kwargs):
                self.state = SimpleNamespace(log_history=[])
                self._evaluations = iter((1.0, 0.5))

            def evaluate(self):
                return {"eval_loss": next(self._evaluations)}

            def evaluate_with_prepared_state(self):
                return {"eval_loss": next(self._evaluations)}, ()

            def _resume_training_state(self, prepared_extensions):
                assert prepared_extensions == ()

            def train(self):
                return SimpleNamespace(training_loss=0.5)

        model = nn.Linear(1, 1)
        model.config = SimpleNamespace(use_cache=True)
        monkeypatch.setattr(helpers, "detect_quantization_method", lambda _model: ("gptq", []))
        monkeypatch.setattr(
            calibration,
            "prepare_calibration_dataset",
            lambda **_kwargs: {"input_ids": torch.zeros((1, 4), dtype=torch.long)},
        )
        monkeypatch.setattr(
            gptq_adapter,
            "save_gptq_state",
            lambda _modules: events.append("snapshot") or {},
        )
        monkeypatch.setattr(
            gptq_adapter,
            "setup_gptq_differentiable",
            lambda _modules, _dev: ({}, [model.weight]),
        )

        def fail_commit(_modules):
            events.append("commit")
            raise RuntimeError("commit failed")

        monkeypatch.setattr(gptq_adapter, "write_back_gptq_params", fail_commit)
        monkeypatch.setattr(
            gptq_adapter,
            "load_gptq_state",
            lambda *_args: events.append("rollback"),
        )
        monkeypatch.setattr(
            gptq_adapter,
            "restore_gptq_original",
            lambda *_args, cleanup=False: events.append(f"cleanup:{cleanup}"),
        )
        monkeypatch.setattr(trainer, "_GlobalPTQTrainer", _Trainer)
        monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)

        process = GlobalPTQDistributed(
            w_distill=0.0,
            w_ntp=1.0,
            use_gradient_checkpointing=False,
            bf16=False,
            output_dir=str(tmp_path),
        )

        with pytest.raises(RuntimeError, match="commit failed"):
            process._run(model, SimpleNamespace(load_tokenizer=lambda: object()))

        assert events == ["snapshot", "commit", "rollback", "cleanup:True"]
        assert {parameter.device.type for parameter in model.parameters()} == {"cpu"}
        assert all(not parameter.requires_grad for parameter in model.parameters())
        assert model.training is False
        assert model.config.use_cache is True

    def test_cleanup_error_waits_for_mandatory_cleanup(self, monkeypatch, tmp_path):
        from onecomp import calibration
        from onecomp.post_process._global_ptq import gptq_adapter, helpers, trainer
        from onecomp.post_process.global_ptq_distributed import GlobalPTQDistributed
        from onecomp.post_process.training_extension import TrainingExtension, TrainingOutcome

        class _TrackingModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = nn.Parameter(torch.ones(1))
                self.config = SimpleNamespace(use_cache=True)
                self.cpu_called = False
                self.eval_called = False

            def cpu(self):
                self.cpu_called = True
                return super().cpu()

            def eval(self):
                self.eval_called = True
                return super().eval()

        class _FailingExtension(TrainingExtension):
            def cleanup(self, context, outcome):
                assert outcome is TrainingOutcome.COMMITTED
                raise RuntimeError("cleanup failed")

        class _Trainer:
            def __init__(self, **_kwargs):
                self.state = SimpleNamespace(log_history=[])
                self._evaluations = iter((1.0, 0.5))

            def evaluate(self):
                return {"eval_loss": next(self._evaluations)}

            def evaluate_with_prepared_state(self):
                return {"eval_loss": next(self._evaluations)}, ()

            def _resume_training_state(self, prepared_extensions):
                assert prepared_extensions == ()

            def train(self):
                return SimpleNamespace(training_loss=0.5)

        restored = []
        monkeypatch.setattr(helpers, "detect_quantization_method", lambda _model: ("gptq", []))
        monkeypatch.setattr(
            calibration,
            "prepare_calibration_dataset",
            lambda **_kwargs: {"input_ids": torch.zeros((1, 4), dtype=torch.long)},
        )
        monkeypatch.setattr(gptq_adapter, "save_gptq_state", lambda _modules: {})
        monkeypatch.setattr(
            gptq_adapter,
            "setup_gptq_differentiable",
            lambda _modules, _dev: ({}, [model.weight]),
        )
        monkeypatch.setattr(
            gptq_adapter,
            "restore_gptq_original",
            lambda *_args, **_kwargs: restored.append(True),
        )
        monkeypatch.setattr(trainer, "_GlobalPTQTrainer", _Trainer)
        monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)

        model = _TrackingModel()
        process = GlobalPTQDistributed(
            w_distill=0.0,
            w_ntp=1.0,
            use_gradient_checkpointing=False,
            bf16=False,
            output_dir=str(tmp_path),
            training_extension=_FailingExtension(),
        )
        model_config = SimpleNamespace(load_tokenizer=lambda: object())

        with pytest.raises(RuntimeError, match="cleanup failed"):
            process._run(model, model_config)

        assert restored == [True]
        assert model.cpu_called
        assert model.eval_called
        assert model.weight.requires_grad is False

    def test_context_separates_global_and_local_rank(self, monkeypatch):
        from onecomp.post_process.global_ptq_distributed import _build_training_context

        monkeypatch.setenv("RANK", "5")
        monkeypatch.setenv("LOCAL_RANK", "1")
        monkeypatch.setenv("WORLD_SIZE", "8")
        model = nn.Linear(1, 1)
        context = _build_training_context(model, "gptq", torch.device("cpu"))

        assert context.model is model
        assert context.method == "gptq"
        assert context.device == torch.device("cpu")
        assert context.global_rank == 5
        assert context.local_rank == 1
        assert context.world_size == 8

    def test_extensions_restore_state_and_cleanup_in_reverse_order(self, monkeypatch, tmp_path):
        from onecomp import calibration
        from onecomp.post_process._global_ptq import gptq_adapter, helpers, trainer
        from onecomp.post_process.global_ptq_distributed import GlobalPTQDistributed
        from onecomp.post_process.training_extension import TrainingExtension, TrainingOutcome

        events = []

        class _Extension(TrainingExtension):
            def __init__(self, name):
                self.name = name
                self.value = 0

            def setup(self, context):
                self.value = 1
                events.append(f"setup:{self.name}")

            def snapshot_state(self, context):
                events.append(f"snapshot:{self.name}")
                return self.value

            def update_parameter_groups(self, context, parameter_groups):
                events.append(f"groups:{self.name}")
                return parameter_groups

            def restore_state(self, context, state):
                self.value = state
                events.append(f"restore:{self.name}")

            def cleanup(self, context, outcome):
                assert self.value == 1
                assert outcome is TrainingOutcome.ROLLED_BACK
                events.append(f"cleanup:{self.name}")

        class _Trainer:
            def __init__(self, **_kwargs):
                self.state = SimpleNamespace(log_history=[])
                self._evaluations = iter((1.0, 2.0))

            def evaluate(self):
                return {"eval_loss": next(self._evaluations)}

            def evaluate_with_prepared_state(self):
                return {"eval_loss": next(self._evaluations)}, ()

            def _resume_training_state(self, prepared_extensions):
                assert prepared_extensions == ()

            def train(self):
                first.value = 9
                second.value = 9
                return SimpleNamespace(training_loss=2.0)

        model = nn.Linear(1, 1)
        model.config = SimpleNamespace(use_cache=True)
        first = _Extension("first")
        second = _Extension("second")
        monkeypatch.setattr(helpers, "detect_quantization_method", lambda _model: ("gptq", []))
        monkeypatch.setattr(
            calibration,
            "prepare_calibration_dataset",
            lambda **_kwargs: {"input_ids": torch.zeros((1, 4), dtype=torch.long)},
        )
        monkeypatch.setattr(gptq_adapter, "save_gptq_state", lambda _modules: {})
        monkeypatch.setattr(
            gptq_adapter,
            "setup_gptq_differentiable",
            lambda _modules, _dev: ({}, [model.weight]),
        )
        monkeypatch.setattr(gptq_adapter, "load_gptq_state", lambda *_args, **_kwargs: None)
        monkeypatch.setattr(gptq_adapter, "restore_gptq_original", lambda *_args, **_kwargs: None)
        monkeypatch.setattr(trainer, "_GlobalPTQTrainer", _Trainer)
        monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)

        process = GlobalPTQDistributed(
            w_distill=0.0,
            w_ntp=1.0,
            use_gradient_checkpointing=False,
            bf16=False,
            output_dir=str(tmp_path),
            training_extensions=(first, second),
        )
        result = process._run(model, SimpleNamespace(load_tokenizer=lambda: object()))

        assert result == {"global_executed": True, "method": "gptq"}
        assert events == [
            "setup:first",
            "snapshot:first",
            "groups:first",
            "setup:second",
            "snapshot:second",
            "groups:second",
            "restore:second",
            "restore:first",
            "cleanup:second",
            "cleanup:first",
        ]

    def test_extension_state_is_restored_after_training_failure(self, monkeypatch, tmp_path):
        from onecomp import calibration
        from onecomp.post_process._global_ptq import gptq_adapter, helpers, trainer
        from onecomp.post_process.global_ptq_distributed import GlobalPTQDistributed
        from onecomp.post_process.training_extension import TrainingExtension, TrainingOutcome

        class _Extension(TrainingExtension):
            def __init__(self):
                self.value = 0
                self.outcome = None

            def setup(self, context):
                self.value = 1

            def snapshot_state(self, context):
                return self.value

            def restore_state(self, context, state):
                self.value = state

            def cleanup(self, context, outcome):
                self.outcome = outcome

        class _Trainer:
            def __init__(self, **_kwargs):
                self.state = SimpleNamespace(log_history=[])

            def evaluate(self):
                return {"eval_loss": 1.0}

            def train(self):
                extension.value = 9
                raise RuntimeError("training failed")

        model = nn.Linear(1, 1)
        model.config = SimpleNamespace(use_cache=True)
        extension = _Extension()
        monkeypatch.setattr(helpers, "detect_quantization_method", lambda _model: ("gptq", []))
        monkeypatch.setattr(
            calibration,
            "prepare_calibration_dataset",
            lambda **_kwargs: {"input_ids": torch.zeros((1, 4), dtype=torch.long)},
        )
        monkeypatch.setattr(gptq_adapter, "save_gptq_state", lambda _modules: {})
        monkeypatch.setattr(
            gptq_adapter,
            "setup_gptq_differentiable",
            lambda _modules, _dev: ({}, [model.weight]),
        )
        monkeypatch.setattr(gptq_adapter, "load_gptq_state", lambda *_args, **_kwargs: None)
        monkeypatch.setattr(gptq_adapter, "restore_gptq_original", lambda *_args, **_kwargs: None)
        monkeypatch.setattr(trainer, "_GlobalPTQTrainer", _Trainer)
        monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)

        process = GlobalPTQDistributed(
            w_distill=0.0,
            w_ntp=1.0,
            use_gradient_checkpointing=False,
            bf16=False,
            output_dir=str(tmp_path),
            training_extension=extension,
        )

        with pytest.raises(RuntimeError, match="training failed"):
            process._run(model, SimpleNamespace(load_tokenizer=lambda: object()))

        assert extension.value == 1
        assert extension.outcome is TrainingOutcome.FAILED

    def test_state_cleanup_errors_preserve_training_failure(self, monkeypatch, tmp_path):
        from onecomp import calibration
        from onecomp.post_process._global_ptq import helpers, trainer
        from onecomp.post_process.global_ptq_distributed import GlobalPTQDistributed

        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
        events = []

        class _State:
            method = "gptq"
            module_states = ()

            def snapshot(self):
                events.append(("snapshot", None))
                return None

            def setup(self, device, *, ste_k=2.0):
                events.append(("setup", device.type))
                return [model.weight], []

            def update_parameter_groups(self, parameter_groups):
                return parameter_groups

            def rollback(self, state):
                events.append(("rollback", state))
                raise RuntimeError("rollback failed")

            def cleanup(self):
                events.append(("cleanup", None))
                raise RuntimeError("cleanup failed")

        class _Trainer:
            def __init__(self, **_kwargs):
                self.state = SimpleNamespace(log_history=[])

            def evaluate(self):
                return {"eval_loss": 1.0}

            def train(self):
                raise RuntimeError("training failed")

        model = nn.Linear(1, 1)
        model.config = SimpleNamespace(use_cache=True)
        monkeypatch.setattr(helpers, "detect_quantization_method", lambda _model: ("gptq", []))
        monkeypatch.setattr(
            calibration,
            "prepare_calibration_dataset",
            lambda **_kwargs: {"input_ids": torch.zeros((1, 4), dtype=torch.long)},
        )
        monkeypatch.setattr(trainer, "_GlobalPTQTrainer", _Trainer)
        monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)

        process = GlobalPTQDistributed(
            w_distill=0.0,
            w_ntp=1.0,
            use_gradient_checkpointing=False,
            bf16=False,
            output_dir=str(tmp_path),
            training_state_factory=lambda _state, _modules: _State(),
        )

        with pytest.raises(RuntimeError, match="training failed"):
            process._run(model, SimpleNamespace(load_tokenizer=lambda: object()))

        assert events == [
            ("snapshot", None),
            ("setup", "cpu"),
            ("rollback", None),
            ("cleanup", None),
        ]
        assert {parameter.device.type for parameter in model.parameters()} == {"cpu"}
        assert all(not parameter.requires_grad for parameter in model.parameters())
        assert model.training is False

    def test_cleanup_errors_preserve_resume_failure_after_commit(self, monkeypatch, tmp_path):
        from onecomp import calibration
        from onecomp.post_process._global_ptq import helpers, trainer
        from onecomp.post_process.global_ptq_distributed import GlobalPTQDistributed

        class _State:
            method = "gptq"
            module_states = ()

            def snapshot(self):
                return {}

            def setup(self, device, *, ste_k=2.0):
                return [model.weight], []

            def update_parameter_groups(self, parameter_groups):
                return parameter_groups

            def commit(self):
                return None

            def cleanup(self):
                raise RuntimeError("cleanup failed")

        class _Trainer:
            def __init__(self, **_kwargs):
                self.state = SimpleNamespace(log_history=[])

            def evaluate(self):
                return {"eval_loss": 1.0}

            def train(self):
                return SimpleNamespace(training_loss=0.5)

            def evaluate_with_prepared_state(self):
                return {"eval_loss": 0.5}, ()

            def _commit_evaluation_state(self, prepared_extensions):
                raise RuntimeError("resume failed")

            def _resume_training_state(self, prepared_extensions):
                raise RuntimeError("resume failed")

        model = nn.Linear(1, 1)
        model.config = SimpleNamespace(use_cache=True)
        monkeypatch.setattr(helpers, "detect_quantization_method", lambda _model: ("gptq", []))
        monkeypatch.setattr(
            calibration,
            "prepare_calibration_dataset",
            lambda **_kwargs: {"input_ids": torch.zeros((1, 4), dtype=torch.long)},
        )
        monkeypatch.setattr(trainer, "_GlobalPTQTrainer", _Trainer)
        monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)

        process = GlobalPTQDistributed(
            w_distill=0.0,
            w_ntp=1.0,
            use_gradient_checkpointing=False,
            bf16=False,
            output_dir=str(tmp_path),
            training_state_factory=lambda _state, _modules: _State(),
        )

        with pytest.raises(RuntimeError, match="resume failed"):
            process._run(model, SimpleNamespace(load_tokenizer=lambda: object()))

        assert {parameter.device.type for parameter in model.parameters()} == {"cpu"}
        assert all(not parameter.requires_grad for parameter in model.parameters())
        assert model.training is False

    def test_commit_restores_evaluated_state_after_extension_resume(self, monkeypatch, tmp_path):
        from onecomp import calibration
        from onecomp.post_process._global_ptq import helpers, trainer
        from onecomp.post_process.global_ptq_distributed import GlobalPTQDistributed
        from onecomp.post_process.training_extension import TrainingExtension

        class _State:
            method = "dbf"
            module_states = ()

            def snapshot(self):
                return model.weight.detach().clone()

            def setup(self, device, *, ste_k=2.0):
                return [model.weight], []

            def update_parameter_groups(self, parameter_groups):
                return parameter_groups

            def prepare_evaluation(self, **kwargs):
                assert kwargs == {"materialize_dbf": True}

            def resume_training(self):
                return None

            def restore_snapshot(self, state):
                model.weight.data.copy_(state)

            def commit(self):
                return None

            def cleanup(self):
                return None

        class _EvaluationWeights(TrainingExtension):
            def prepare_evaluation(self, context):
                self.backup = model.weight.detach().clone()
                model.weight.data.fill_(7.0)

            def resume_training(self, context):
                model.weight.data.copy_(self.backup)

        class _Trainer:
            def __init__(self, **kwargs):
                self.state = SimpleNamespace(log_history=[])
                self.quantization_state = kwargs["quantization_state"]
                self.training_context = kwargs["training_context"]
                self.training_extensions = kwargs["training_extensions"]

            def evaluate(self):
                return {"eval_loss": 10.0}

            def train(self):
                model.weight.data.fill_(3.0)
                return SimpleNamespace(training_loss=3.0)

            def evaluate_with_prepared_state(self):
                for extension in self.training_extensions:
                    extension.prepare_evaluation(self.training_context)
                self.quantization_state.prepare_evaluation(materialize_dbf=True)
                return {"eval_loss": 5.0}, list(self.training_extensions)

            def _resume_training_state(self, prepared_extensions):
                self.quantization_state.resume_training()
                for extension in reversed(prepared_extensions):
                    extension.resume_training(self.training_context)

        model = nn.Linear(1, 1, bias=False)
        model.config = SimpleNamespace(use_cache=True)
        model.weight.data.fill_(1.0)
        monkeypatch.setattr(helpers, "detect_quantization_method", lambda _model: ("dbf", []))
        monkeypatch.setattr(
            calibration,
            "prepare_calibration_dataset",
            lambda **_kwargs: {"input_ids": torch.zeros((1, 4), dtype=torch.long)},
        )
        monkeypatch.setattr(trainer, "_GlobalPTQTrainer", _Trainer)
        monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)

        process = GlobalPTQDistributed(
            w_distill=0.0,
            w_ntp=1.0,
            use_gradient_checkpointing=False,
            bf16=False,
            output_dir=str(tmp_path),
            training_extension=_EvaluationWeights(),
            training_state_factory=lambda _state, _modules: _State(),
        )

        result = process._run(model, SimpleNamespace(load_tokenizer=lambda: object()))

        assert result == {"global_executed": True, "method": "dbf"}
        assert model.weight.item() == 7.0

    def test_setup_failure_cleans_up_initialized_extensions_in_reverse_order(
        self, monkeypatch, tmp_path
    ):
        from onecomp import calibration
        from onecomp.post_process._global_ptq import gptq_adapter, helpers
        from onecomp.post_process.global_ptq_distributed import GlobalPTQDistributed
        from onecomp.post_process.training_extension import TrainingExtension, TrainingOutcome

        events = []

        class _Extension(TrainingExtension):
            def __init__(self, name, fails=False):
                self.name = name
                self.fails = fails

            def setup(self, context):
                events.append(f"setup:{self.name}")
                if self.fails:
                    raise RuntimeError("setup failed")

            def cleanup(self, context, outcome):
                assert outcome is TrainingOutcome.FAILED
                events.append(f"cleanup:{self.name}")

        model = nn.Linear(1, 1)
        model.config = SimpleNamespace(use_cache=True)
        first = _Extension("first")
        second = _Extension("second", fails=True)
        monkeypatch.setattr(helpers, "detect_quantization_method", lambda _model: ("gptq", []))
        monkeypatch.setattr(
            calibration,
            "prepare_calibration_dataset",
            lambda **_kwargs: {"input_ids": torch.zeros((1, 4), dtype=torch.long)},
        )
        monkeypatch.setattr(gptq_adapter, "save_gptq_state", lambda _modules: {})
        monkeypatch.setattr(
            gptq_adapter,
            "setup_gptq_differentiable",
            lambda _modules, _dev: ({}, [model.weight]),
        )
        monkeypatch.setattr(gptq_adapter, "load_gptq_state", lambda *_args, **_kwargs: None)
        monkeypatch.setattr(gptq_adapter, "restore_gptq_original", lambda *_args, **_kwargs: None)
        monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)

        process = GlobalPTQDistributed(
            w_distill=0.0,
            w_ntp=1.0,
            use_gradient_checkpointing=False,
            bf16=False,
            output_dir=str(tmp_path),
            training_extensions=(first, second),
        )

        with pytest.raises(RuntimeError, match="setup failed"):
            process._run(model, SimpleNamespace(load_tokenizer=lambda: object()))

        assert events == ["setup:first", "setup:second", "cleanup:second", "cleanup:first"]


class _PlainPostProcessModel(nn.Module):
    """Schema-valid model with no quantized inference layers."""

    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(2, 2)
        self.config = SimpleNamespace(quantization_config=valid_quant_config())


class TestGlobalPTQDistributedSkipMetadata:
    """Regression tests for early-return audit metadata."""

    def test_not_quantized_skip_records_reason(self):
        from onecomp.post_process.global_ptq_distributed import GlobalPTQDistributed

        model = _PlainPostProcessModel()
        GlobalPTQDistributed().run(model, object())

        entry = model.config.quantization_config["onecomp_post_processes"][-1]
        assert entry["class"] == "GlobalPTQDistributed"
        assert entry["executed"] is False
        assert entry["reason"] == "not_quantized"

    def test_teacher_device_default_and_configuration(self):
        from onecomp.post_process.global_ptq_distributed import GlobalPTQDistributed

        assert GlobalPTQDistributed().teacher_device is None
        assert GlobalPTQDistributed(teacher_device="cpu").teacher_device == "cpu"

    def test_unsupported_method_skip_records_reason(self, monkeypatch):
        from onecomp.post_process._global_ptq import helpers
        from onecomp.post_process.global_ptq_distributed import GlobalPTQDistributed

        monkeypatch.setattr(
            helpers,
            "detect_quantization_method",
            lambda _model: ("onebit", []),
        )

        model = _PlainPostProcessModel()
        GlobalPTQDistributed().run(model, object())

        entry = model.config.quantization_config["onecomp_post_processes"][-1]
        assert entry["executed"] is False
        assert entry["reason"] == "unsupported_method_onebit"

    def test_no_params_skip_records_reason(self, monkeypatch):
        """A supported method with zero trainable params records ``no_params``."""
        from onecomp import calibration
        from onecomp.post_process._global_ptq import gptq_adapter, helpers
        from onecomp.post_process.global_ptq_distributed import GlobalPTQDistributed

        # Reach the trainable-parameter check with a supported method but no
        # differentiable parameters, without loading real calibration data.
        monkeypatch.setattr(
            helpers,
            "detect_quantization_method",
            lambda _model: ("gptq", []),
        )
        monkeypatch.setattr(
            calibration,
            "prepare_calibration_dataset",
            lambda **_k: {"input_ids": torch.zeros((1, 4), dtype=torch.long)},
        )
        monkeypatch.setattr(
            gptq_adapter,
            "setup_gptq_differentiable",
            lambda _modules, _dev: ({}, []),
        )
        # This build of torch is CUDA-enabled but the box may have no driver;
        # the skip path's cache cleanup must not force CUDA initialization.
        monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
        fake_model_config = SimpleNamespace(load_tokenizer=lambda: object())

        model = _PlainPostProcessModel()
        GlobalPTQDistributed().run(model, fake_model_config)

        entry = model.config.quantization_config["onecomp_post_processes"][-1]
        assert entry["class"] == "GlobalPTQDistributed"
        assert entry["executed"] is False
        assert entry["reason"] == "no_params"


# ---------------------------------------------------------------------------
# Unit tests — GlobalPTQDistributed dataclass
# ---------------------------------------------------------------------------


class TestGlobalPTQDistributedDataclass:
    """Verify dataclass defaults and construction."""

    def test_defaults(self):
        from onecomp.post_process.global_ptq_distributed import GlobalPTQDistributed

        g = GlobalPTQDistributed()
        assert g.w_distill == 1.0
        assert g.w_ntp == 0.0
        assert g.temperature == 1.0
        assert g.epochs == 5
        assert g.gptq_lr == 1e-5
        assert g.dbf_lr == 5e-5
        assert g.deepspeed_config is None
        assert g.use_gradient_checkpointing is True
        assert g.bf16 is True
        assert g.per_device_train_batch_size == 1
        assert g.gradient_accumulation_steps == 1
        assert g.calibration_config is not None
        assert g.calibration_config.num_calibration_samples == 128
        assert g.calibration_config.strategy == "drop_rand"
        assert g.output_dir is None
        assert g.lr_scheduler_type == "cosine"
        assert g.logging_steps == 1
        assert g.report_to == "none"

    def test_name_auto_set(self):
        from onecomp.post_process.global_ptq_distributed import GlobalPTQDistributed

        g = GlobalPTQDistributed()
        assert g.name == "GlobalPTQDistributed"

    def test_custom_params(self):
        from onecomp.post_process.global_ptq_distributed import GlobalPTQDistributed

        g = GlobalPTQDistributed(
            w_distill=0.0,
            w_ntp=1.0,
            epochs=3,
            gptq_lr=2e-5,
        )
        assert g.w_distill == 0.0
        assert g.w_ntp == 1.0
        assert g.epochs == 3
        assert g.gptq_lr == 2e-5

    def test_importable_from_top_level(self):
        from onecomp import GlobalPTQDistributed  # noqa: F401

    def test_fractional_warmup_steps_are_supported(self, tmp_path):
        from transformers import TrainingArguments

        args = TrainingArguments(
            output_dir=str(tmp_path),
            warmup_steps=0.1,
        )
        assert args.warmup_steps == pytest.approx(0.1)


# ---------------------------------------------------------------------------
# Unit tests — validation
# ---------------------------------------------------------------------------


class TestGlobalPTQDistributedValidation:
    """Verify early validation catches bad parameters."""

    def test_both_loss_weights_zero_raises(self):
        from onecomp.post_process.global_ptq_distributed import GlobalPTQDistributed

        with pytest.raises(ValueError, match="Both w_distill and w_ntp are 0"):
            GlobalPTQDistributed(w_distill=0.0, w_ntp=0.0)

    def test_custom_calibration_config_stored(self):
        from onecomp import CalibrationConfig
        from onecomp.post_process.global_ptq_distributed import GlobalPTQDistributed

        cc = CalibrationConfig(
            calibration_dataset="wikitext2",
            num_calibration_samples=64,
            strategy="drop_head",
        )
        g = GlobalPTQDistributed(calibration_config=cc)
        assert g.calibration_config.calibration_dataset == "wikitext2"
        assert g.calibration_config.num_calibration_samples == 64
        assert g.calibration_config.strategy == "drop_head"

    def test_custom_output_dir_stored(self):
        from onecomp.post_process.global_ptq_distributed import GlobalPTQDistributed

        g = GlobalPTQDistributed(output_dir="/tmp/my_output")
        assert g.output_dir == "/tmp/my_output"

    def test_custom_lr_scheduler_stored(self):
        from onecomp.post_process.global_ptq_distributed import GlobalPTQDistributed

        g = GlobalPTQDistributed(lr_scheduler_type="linear")
        assert g.lr_scheduler_type == "linear"

    def test_custom_report_to_stored(self):
        from onecomp.post_process.global_ptq_distributed import GlobalPTQDistributed

        g = GlobalPTQDistributed(report_to="wandb")
        assert g.report_to == "wandb"

    def test_custom_logging_steps_stored(self):
        from onecomp.post_process.global_ptq_distributed import GlobalPTQDistributed

        g = GlobalPTQDistributed(logging_steps=10)
        assert g.logging_steps == 10


# ---------------------------------------------------------------------------
# Unit tests — GlobalPTQ calibration_dataset parameter
# ---------------------------------------------------------------------------


class TestGlobalPTQCalibrationConfig:
    """Verify GlobalPTQ accepts CalibrationConfig."""

    def test_default_calibration_config(self):
        from onecomp import CalibrationConfig
        from onecomp.post_process.global_ptq import GlobalPTQ

        g = GlobalPTQ()
        assert isinstance(g.calibration_config, CalibrationConfig)

    def test_custom_calibration_config_stored(self):
        from onecomp import CalibrationConfig
        from onecomp.post_process.global_ptq import GlobalPTQ

        cc = CalibrationConfig(calibration_dataset="wikitext2", num_calibration_samples=64)
        g = GlobalPTQ(calibration_config=cc)
        assert g.calibration_config.calibration_dataset == "wikitext2"
        assert g.calibration_config.num_calibration_samples == 64


# ---------------------------------------------------------------------------
# Integration tests — require CUDA + TinyLlama
# ---------------------------------------------------------------------------

MODEL_ID = "TinyLlama/TinyLlama-1.1B-intermediate-step-1431k-3T"

_requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA not available",
)


@pytest.fixture(scope="module")
def quantized_tiny_llama():
    """Quantize TinyLlama with GPTQ and return the quantized model + config."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")

    from onecomp import GPTQ, CalibrationConfig, ModelConfig, Runner, setup_logger

    setup_logger()

    model_config = ModelConfig(model_id=MODEL_ID, device="cuda:0")
    quantizer = GPTQ(wbits=4, groupsize=128)

    runner = Runner(
        model_config=model_config,
        quantizer=quantizer,
        calibration_config=CalibrationConfig(
            max_length=512,
            num_calibration_samples=8,
        ),
    )
    runner.run()

    model, _tokenizer = runner.create_quantized_model(
        pack_weights=False,
        use_gemlite=False,
    )

    yield model, model_config

    del model, runner
    gc.collect()
    torch.cuda.empty_cache()


@_requires_cuda
class TestGlobalPTQDistributedIntegration:
    """Integration tests: GlobalPTQDistributed on quantized TinyLlama."""

    @pytest.mark.slow
    def test_run_completes_without_error(self, quantized_tiny_llama):
        """GlobalPTQDistributed.run() on TinyLlama completes without raising."""
        model, model_config = quantized_tiny_llama
        from onecomp import CalibrationConfig
        from onecomp.post_process.global_ptq_distributed import GlobalPTQDistributed

        gptq = GlobalPTQDistributed(
            epochs=1,
            gptq_lr=1e-4,
            calibration_config=CalibrationConfig(
                num_calibration_samples=4,
                max_length=128,
            ),
            eval_interval=1,
        )
        gptq.run(model, model_config)

    @pytest.mark.slow
    def test_model_on_cpu_after_run(self, quantized_tiny_llama):
        """After run(), model should be on CPU."""
        model, _config = quantized_tiny_llama
        devices = {str(p.device) for p in model.parameters()}
        assert devices == {"cpu"}, f"Expected CPU, got {devices}"

    @pytest.mark.slow
    def test_model_in_eval_mode(self, quantized_tiny_llama):
        """After run(), model should be in eval mode."""
        model, _config = quantized_tiny_llama
        assert not model.training

    @pytest.mark.slow
    def test_gptq_layers_preserved(self, quantized_tiny_llama):
        """GPTQ layers should still exist after training."""
        model, _config = quantized_tiny_llama
        from onecomp.quantizer.gptq.gptq_layer import GPTQLinear

        gptq_count = sum(1 for _n, m in model.named_modules() if isinstance(m, GPTQLinear))
        assert gptq_count > 0

    @pytest.mark.slow
    def test_use_cache_restored_after_run(self, quantized_tiny_llama):
        """model.config.use_cache is restored after run() completes.

        Before fix, use_cache was set to False for gradient checkpointing
        but never restored.  After fix, original value is saved and restored.
        """
        model, _config = quantized_tiny_llama
        assert (
            getattr(model.config, "use_cache", None) is True
        ), "use_cache should be restored to True after run() completes"


@_requires_cuda
class TestGlobalPTQDistributedGptqRollback:
    """Regression: GPTQ rollback must not be overwritten by write_back.

    With an excessively high learning rate, training degrades eval_loss,
    triggering a rollback to initial state.  Before the fix,
    write_back_gptq_params() was called unconditionally after rollback,
    copying _opt_scales/_opt_zeros (trained, bad values) back into the
    GPTQLinear buffers, effectively nullifying the rollback.
    """

    @pytest.fixture(scope="class")
    def rollback_result(self):
        """Run GlobalPTQDistributed with extreme LR to force rollback."""
        if not torch.cuda.is_available():
            pytest.skip("CUDA not available")

        from onecomp import GPTQ, CalibrationConfig, ModelConfig, Runner, setup_logger
        from onecomp.post_process.global_ptq_distributed import GlobalPTQDistributed
        from onecomp.quantizer.gptq.gptq_layer import GPTQLinear

        setup_logger()

        model_config = ModelConfig(model_id=MODEL_ID, device="cuda:0")
        quantizer = GPTQ(wbits=4, groupsize=128)
        runner = Runner(
            model_config=model_config,
            quantizer=quantizer,
            calibration_config=CalibrationConfig(
                max_length=512,
                num_calibration_samples=8,
            ),
        )
        runner.run()
        model, _tok = runner.create_quantized_model(
            pack_weights=False,
            use_gemlite=False,
        )

        initial_scales = {
            name: mod.scales.clone()
            for name, mod in model.named_modules()
            if isinstance(mod, GPTQLinear)
        }

        gptq = GlobalPTQDistributed(
            epochs=2,
            gptq_lr=100.0,
            calibration_config=CalibrationConfig(
                num_calibration_samples=4,
                max_length=128,
            ),
            eval_interval=1,
        )
        gptq.run(model, model_config)

        final_scales = {
            name: mod.scales.clone()
            for name, mod in model.named_modules()
            if isinstance(mod, GPTQLinear)
        }

        yield initial_scales, final_scales, gptq

        del model, runner
        gc.collect()
        torch.cuda.empty_cache()

    @pytest.mark.slow
    def test_rollback_preserves_initial_gptq_params(self, rollback_result):
        """After rollback, GPTQ scales must match the initial snapshot."""
        initial_scales, final_scales, _gptq = rollback_result
        for name in initial_scales:
            assert torch.equal(initial_scales[name].cpu(), final_scales[name].cpu()), (
                f"GPTQ scales for {name} differ after rollback — "
                "write_back_gptq_params may have overwritten the rollback"
            )


@_requires_cuda
class TestGlobalPTQDistributedNTP:
    """Integration tests: GlobalPTQDistributed with NTP loss."""

    @pytest.mark.slow
    def test_ntp_only_mode(self, quantized_tiny_llama):
        """QAT mode (w_distill=0, w_ntp=1) completes without error."""
        model, model_config = quantized_tiny_llama
        from onecomp import CalibrationConfig
        from onecomp.post_process.global_ptq_distributed import GlobalPTQDistributed

        gptq = GlobalPTQDistributed(
            epochs=1,
            gptq_lr=1e-4,
            calibration_config=CalibrationConfig(
                num_calibration_samples=4,
                max_length=128,
            ),
            eval_interval=1,
            w_distill=0.0,
            w_ntp=1.0,
        )
        gptq.run(model, model_config)

    @pytest.mark.slow
    def test_ntp_only_skips_teacher(self, quantized_tiny_llama, monkeypatch):
        """QAT mode should never call load_model for the teacher."""
        model, model_config = quantized_tiny_llama
        from onecomp.post_process.global_ptq_distributed import GlobalPTQDistributed

        load_calls = []
        original_load = model_config.load_model

        def tracking_load(*args, **kwargs):
            load_calls.append(1)
            return original_load(*args, **kwargs)

        monkeypatch.setattr(model_config, "load_model", tracking_load)

        from onecomp import CalibrationConfig

        gptq = GlobalPTQDistributed(
            epochs=1,
            gptq_lr=1e-4,
            calibration_config=CalibrationConfig(
                num_calibration_samples=4,
                max_length=128,
            ),
            w_distill=0.0,
            w_ntp=1.0,
        )
        gptq.run(model, model_config)
        assert len(load_calls) == 0, "Teacher model should not be loaded when w_distill=0"

    @pytest.mark.slow
    def test_combined_loss(self, quantized_tiny_llama):
        """Combined KL + NTP loss completes without error."""
        model, model_config = quantized_tiny_llama
        from onecomp import CalibrationConfig
        from onecomp.post_process.global_ptq_distributed import GlobalPTQDistributed

        gptq = GlobalPTQDistributed(
            epochs=1,
            gptq_lr=1e-4,
            calibration_config=CalibrationConfig(
                num_calibration_samples=4,
                max_length=128,
            ),
            eval_interval=1,
            w_distill=1.0,
            w_ntp=0.5,
        )
        gptq.run(model, model_config)


@_requires_cuda
class TestGlobalPTQDistributedCustomData:
    """Integration tests: custom calibration data and output settings."""

    @pytest.mark.slow
    def test_custom_calibration_dataset(self, quantized_tiny_llama, tmp_path):
        """Run with user-provided text data instead of C4."""
        model, model_config = quantized_tiny_llama
        import json

        from onecomp.post_process.global_ptq_distributed import GlobalPTQDistributed

        long_text = "The quick brown fox jumps over the lazy dog. " * 50
        custom_texts = [long_text] * 8

        # Save to a temporary jsonl file as per new API requirements (str only for dataset)
        temp_file = tmp_path / "custom_data.jsonl"
        with open(temp_file, "w") as f:
            for text in custom_texts:
                f.write(json.dumps({"text": text}) + "\n")

        from onecomp import CalibrationConfig

        gptq = GlobalPTQDistributed(
            epochs=1,
            gptq_lr=1e-4,
            calibration_config=CalibrationConfig(
                calibration_dataset=str(temp_file),
                num_calibration_samples=4,
                max_length=128,
            ),
        )
        gptq.run(model, model_config)

        devices = {str(p.device) for p in model.parameters()}
        assert devices == {"cpu"}

    @pytest.mark.slow
    def test_custom_output_dir(self, quantized_tiny_llama, tmp_path):
        """Trainer outputs go to the user-specified directory."""
        model, model_config = quantized_tiny_llama
        from onecomp.post_process.global_ptq_distributed import GlobalPTQDistributed

        out = str(tmp_path / "ptq_output")

        from onecomp import CalibrationConfig

        gptq = GlobalPTQDistributed(
            epochs=1,
            gptq_lr=1e-4,
            calibration_config=CalibrationConfig(
                num_calibration_samples=4,
                max_length=128,
            ),
            output_dir=out,
        )
        gptq.run(model, model_config)

        import os

        assert os.path.isdir(out), "output_dir should be created by Trainer"

    @pytest.mark.slow
    def test_linear_lr_scheduler(self, quantized_tiny_llama):
        """Non-default LR scheduler should work."""
        model, model_config = quantized_tiny_llama
        from onecomp import CalibrationConfig
        from onecomp.post_process.global_ptq_distributed import GlobalPTQDistributed

        gptq = GlobalPTQDistributed(
            epochs=1,
            gptq_lr=1e-4,
            calibration_config=CalibrationConfig(
                num_calibration_samples=4,
                max_length=128,
            ),
            lr_scheduler_type="linear",
        )
        gptq.run(model, model_config)


@_requires_cuda
class TestGlobalPTQDistributedViaRunner:
    """Test GlobalPTQDistributed integrated with Runner.run()."""

    @pytest.mark.slow
    def test_runner_with_distributed_ptq(self):
        """Runner with GlobalPTQDistributed runs end-to-end."""
        from onecomp import GPTQ, CalibrationConfig, ModelConfig, Runner, setup_logger
        from onecomp.post_process.global_ptq_distributed import GlobalPTQDistributed

        setup_logger()

        model_config = ModelConfig(model_id=MODEL_ID, device="cuda:0")
        quantizer = GPTQ(wbits=4, groupsize=128)

        post = GlobalPTQDistributed(
            epochs=1,
            gptq_lr=1e-4,
            calibration_config=CalibrationConfig(
                num_calibration_samples=4,
                max_length=128,
            ),
            eval_interval=1,
        )

        runner = Runner(
            model_config=model_config,
            quantizer=quantizer,
            calibration_config=CalibrationConfig(
                max_length=512,
                num_calibration_samples=8,
            ),
            post_processes=[post],
        )
        runner.run()

        assert runner.quantized_model is not None

        from onecomp.quantizer.gptq.gptq_layer import GPTQLinear

        gptq_count = sum(
            1 for _n, m in runner.quantized_model.named_modules() if isinstance(m, GPTQLinear)
        )
        assert gptq_count > 0

        del runner
        gc.collect()
        torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# Unit tests — ds_zero2.json file location
# ---------------------------------------------------------------------------


class TestDsConfigFileLocation:
    """Verify ds_zero2.json exists at the correct test directory path."""

    def test_ds_zero2_json_exists(self):
        """The DeepSpeed config file exists in the test directory."""
        config_path = os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            "ds_zero2.json",
        )
        assert os.path.isfile(config_path), f"ds_zero2.json not found at {config_path}"

    def test_ds_zero2_json_is_valid(self):
        """The config is valid JSON with ZeRO stage 2."""
        import json

        config_path = os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            "ds_zero2.json",
        )
        with open(config_path) as f:
            config = json.load(f)
        assert "zero_optimization" in config
        assert config["zero_optimization"]["stage"] == 2
