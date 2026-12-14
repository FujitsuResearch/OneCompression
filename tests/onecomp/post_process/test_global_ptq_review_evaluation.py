"""Regression tests for GlobalPTQ evaluation-state transactions.

Copyright 2025-2026 Fujitsu Ltd.

Synthetic CPU models exercise the real training loop, KL loss, and evaluation;
only calibration loading, method detection, and quantization storage are fake.
"""

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from onecomp.post_process._global_ptq import core, helpers
from onecomp.post_process._global_ptq.training_state import _QuantizationTrainingState
from onecomp.post_process.global_ptq import GlobalPTQ
from onecomp.post_process.training_extension import TrainingExtension, TrainingOutcome


class _LogitModel(nn.Module):
    def __init__(self, value=2.0, events=None):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(float(value)))
        self.register_buffer("inference_logits", None)
        self.config = SimpleNamespace(use_cache=True)
        self.events = events

    def forward(self, input_ids):
        assert input_ids.device.type == "cpu"
        assert self.weight.device.type == "cpu"
        if self.events is not None:
            phase = "train" if torch.is_grad_enabled() else "eval"
            self.events.append(f"forward:{phase}")
        logits = torch.stack((self.weight, -self.weight))
        if self.inference_logits is not None:
            logits = self.inference_logits + logits * 0
        return (logits.expand(*input_ids.shape, 2),)


class _WeightState:
    """Intentionally knows nothing about extension buffers or forward hooks."""

    method = "gptq"
    module_states = ()

    def __init__(self, model, events, failure, error):
        self.model = model
        self.events = events
        self.failure = failure
        self.error = error
        self.snapshots = []
        self.restored = []
        self.rolled_back = []

    def setup(self, device, *, ste_k=2.0):
        assert device == torch.device("cpu")
        self.model.weight.requires_grad_(True)
        return [self.model.weight], []

    def update_parameter_groups(self, parameter_groups):
        return parameter_groups

    def snapshot(self):
        self.events.append("quant:snapshot")
        if self.failure == "quant_snapshot" and self.model.weight.item() == 4.0:
            raise self.error
        state = self.model.weight.detach().clone()
        self.snapshots.append(state)
        return state

    def restore_snapshot(self, state):
        self.events.append("quant:restore")
        if self.failure == "quant_restore":
            raise self.error
        self.restored.append(state)
        with torch.no_grad():
            self.model.weight.copy_(state)

    def prepare_evaluation(self, **kwargs):
        self.events.append("quant:prepare")

    def resume_training(self):
        self.events.append("quant:resume")

    def commit(self):
        # A stale trainable value must never overwrite an accepted snapshot.
        self.events.append("quant:commit")
        with torch.no_grad():
            self.model.weight.fill_(99.0)

    def rollback(self, state):
        self.events.append("quant:rollback")
        self.rolled_back.append(state)
        with torch.no_grad():
            self.model.weight.copy_(state)

    def cleanup(self):
        self.events.append("quant:cleanup")


class _EvaluationLogits(TrainingExtension):
    """Own mutable inference buffers independently of quantization storage."""

    def __init__(self, name, model, events, candidates, failure, error):
        self.name = name
        self.model = model
        self.events = events
        self.candidates = candidates
        self.failure = failure
        self.error = error
        self.buffer_name = f"review_logits_{name}"
        self.active = False
        self.epoch = -1
        self.initial_states = []
        self.evaluation_states = []
        self.restored_initial = []
        self.restored_evaluation = []
        self.outcomes = []
        self.evaluated_values = []

    @property
    def buffer(self):
        return getattr(self.model, self.buffer_name)

    def event(self, operation):
        self.events.append(f"{self.name}:{operation}")

    def fail(self, operation):
        if self.failure == f"extension_{operation}" and self.name == "first":
            raise self.error

    def setup(self, context):
        assert context.device == torch.device("cpu")
        self.model.register_buffer(self.buffer_name, torch.tensor([2.0, -2.0]))

        def override(_module, _inputs, output):
            if self.active:
                self.evaluated_values.append(self.buffer[0].item())
                return (self.buffer.expand_as(output[0]),)
            return output

        self.hook = self.model.register_forward_hook(override)

    def snapshot_state(self, context):
        self.event("snapshot_initial")
        state = {"initial_only": self.buffer.detach().clone()}
        self.initial_states.append(state)
        return state

    def restore_state(self, context, state):
        self.event("restore_initial")
        assert state is self.initial_states[0]
        self.restored_initial.append(state)
        self.buffer.copy_(state["initial_only"])
        self.active = False

    def on_epoch_start(self, context, epoch, total_epochs):
        assert total_epochs >= 2
        self.epoch = epoch
        self.event(f"epoch:{epoch}")
        with torch.no_grad():
            self.model.weight.fill_(4.0 + epoch)

    def after_optimizer_step(self, context, optimizer):
        # The real KL objective must have backpropagated, even at zero LR.
        assert self.model.weight.grad is not None
        assert torch.isfinite(self.model.weight.grad)
        assert self.model.weight.grad.abs().item() > 0
        self.event("optimizer_step")

    def prepare_evaluation(self, context):
        self.event("prepare")
        value = 2.0 if self.epoch < 0 else self.candidates[self.epoch]
        self.buffer.copy_(torch.tensor([value, -value]))
        self.active = True

    def resume_training(self, context):
        self.event("resume")
        # Mutate the very same buffer: snapshots aliasing it will be corrupted.
        self.buffer.fill_(-7.0)
        self.active = False

    def snapshot_evaluation_state(self, context):
        self.event("snapshot_evaluation")
        assert self.active
        self.fail("snapshot")
        state = {"evaluation_only": self.buffer.detach().clone()}
        assert state["evaluation_only"].data_ptr() != self.buffer.data_ptr()
        assert not state["evaluation_only"].requires_grad
        self.evaluation_states.append(state)
        return state

    def restore_evaluation_state(self, context, state):
        self.event("restore_evaluation")
        # Quantization restoration must happen before any extension restore.
        assert self.model.weight.item() == 4.0
        assert state is self.evaluation_states[0]
        self.fail("restore")
        self.restored_evaluation.append(state)
        self.buffer.copy_(state["evaluation_only"])
        self.active = True

    def commit_evaluation(self, context):
        self.event("commit")
        assert self.active
        assert torch.equal(self.buffer, torch.zeros(2))
        self.fail("commit")

    def cleanup(self, context, outcome):
        self.event("cleanup")
        self.outcomes.append(outcome)
        if outcome is TrainingOutcome.COMMITTED:
            # Replace the temporary hook with persistent inference state.
            self.model.inference_logits = self.buffer.detach().clone()
        self.hook.remove()
        delattr(self.model, self.buffer_name)


@pytest.fixture
def scenario(monkeypatch):
    def make(*, candidates=(0.0, 3.0), names=("first",), failure=None):
        events = []
        error = RuntimeError(f"sentinel {failure}")
        model = _LogitModel(events=events)
        state = _WeightState(model, events, failure, error)
        extensions = tuple(
            _EvaluationLogits(name, model, events, candidates, failure, error) for name in names
        )
        # Real KL uses batchmean: one token gives log(cosh(2)) ~= 1.325.
        batches = [torch.ones((1, 1), dtype=torch.long)]
        teachers = []

        def load_model(**kwargs):
            assert kwargs == {"device_map": "cpu"}
            teacher = _LogitModel(0.0)
            teachers.append(teacher)
            return teacher

        def factory(default, modules):
            assert default.method == "gptq"
            assert modules == ()
            events.append("factory")
            return state

        # Core imports detection eagerly; the outer entry imports it lazily.
        for module in (core, helpers):
            monkeypatch.setattr(module, "detect_quantization_method", lambda _m: ("gptq", []))
        monkeypatch.setattr(core, "_prepare_dataloader", lambda *_a, **_kw: batches)
        monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
        options = dict(
            epochs=len(candidates),
            gptq_lr=0.0,
            student_device="cpu",
            teacher_device="cpu",
            use_gradient_checkpointing=False,
            training_extensions=extensions,
            training_state_factory=factory,
        )
        config = SimpleNamespace(load_model=load_model)

        def run(outer=False):
            if outer:
                return GlobalPTQ(**options)._run(model, config)
            return core.run_kl_distillation(model, config, **options)

        return SimpleNamespace(
            model=model,
            state=state,
            extensions=extensions,
            events=events,
            error=error,
            batches=batches,
            teachers=teachers,
            run=run,
        )

    return make


def _assert_cleaned(case, outcome):
    for extension in case.extensions:
        assert extension.outcomes == [outcome]
        assert not hasattr(case.model, extension.buffer_name)
    assert not case.model._forward_hooks
    assert case.events.count("factory") == 1


@pytest.mark.parametrize("outer", [False, True], ids=["core", "global_ptq"])
def test_best_real_kl_restores_independent_quant_and_extension_snapshots(scenario, outer):
    case = scenario()
    result = case.run(outer)
    extension = case.extensions[0]

    assert result["epochs"] == 2
    assert result["initial_kl"] == pytest.approx(1.3250027, abs=1e-6)
    assert result["best_kl"] == pytest.approx(0.0, abs=1e-7)
    assert result["final_kl"] == pytest.approx(result["best_kl"], abs=1e-7)
    assert result["improvement_pct"] == pytest.approx(100.0)
    assert case.events.count("forward:train") == 2
    assert case.events.count("forward:eval") == 4
    assert case.events.count("first:optimizer_step") == 2
    assert extension.evaluated_values == [2.0, 0.0, 3.0]
    assert case.model.weight.item() == 4.0  # Last training value was 5, not 4.
    assert "quant:commit" not in case.events
    assert case.events.count("first:commit") == 1
    assert case.events.count("first:snapshot_initial") == 1
    assert not extension.restored_initial  # Legacy rollback snapshots are not candidates.
    assert len(extension.evaluation_states) == 1
    assert extension.restored_evaluation[0] is extension.evaluation_states[0]
    initial = extension.initial_states[0]["initial_only"]
    best = extension.evaluation_states[0]["evaluation_only"]
    assert initial.data_ptr() != best.data_ptr()
    assert torch.equal(initial, torch.tensor([2.0, -2.0]))
    assert torch.equal(best, torch.zeros(2))
    expected_snapshots = [2.0, 2.0, 4.0] if outer else [2.0, 4.0]
    assert [s.item() for s in case.state.snapshots] == expected_snapshots
    assert case.state.restored[0] is case.state.snapshots[-1]
    assert len({s.data_ptr() for s in case.state.snapshots}) == len(case.state.snapshots)
    assert not case.state.rolled_back
    _assert_cleaned(case, TrainingOutcome.COMMITTED)

    events = case.events
    assert events.index("quant:restore") < events.index("first:restore_evaluation")
    assert events.index("first:restore_evaluation") < events.index("first:commit")
    assert events.index("first:commit") < events.index("first:cleanup")
    assert events[-1] == "forward:eval"
    assert events.index("first:cleanup") < len(events) - 1
    # Evaluate the actual returned, cleaned model, not an earlier prepared view.
    actual = core.eval_kl(case.model, _LogitModel(0.0), case.batches, torch.device("cpu"))
    assert actual == pytest.approx(result["final_kl"], abs=1e-7)
    assert not case.model.training
    assert all(not parameter.requires_grad for parameter in case.model.parameters())
    assert all(not parameter.requires_grad for parameter in case.teachers[0].parameters())


def test_two_extensions_restore_before_reverse_order_commit_and_cleanup(scenario):
    case = scenario(names=("first", "second"))
    result = case.run()
    relevant = [
        event
        for event in case.events
        if event == "quant:restore"
        or event.endswith((":restore_evaluation", ":commit", ":cleanup"))
    ]
    assert relevant == [
        "quant:restore",
        "first:restore_evaluation",
        "second:restore_evaluation",
        "second:commit",
        "first:commit",
        "quant:cleanup",
        "second:cleanup",
        "first:cleanup",
    ]
    assert result["final_kl"] == pytest.approx(0.0, abs=1e-7)
    _assert_cleaned(case, TrainingOutcome.COMMITTED)


@pytest.mark.parametrize("outer", [False, True], ids=["core", "global_ptq"])
def test_no_improvement_restores_initial_state_and_never_commits(scenario, outer):
    # Equal-to-initial is not an improvement; the second epoch is strictly worse.
    case = scenario(candidates=(2.0, 3.0), names=("first", "second"))
    result = case.run(outer)
    assert result["initial_kl"] == pytest.approx(1.3250027, abs=1e-6)
    assert result["best_kl"] == pytest.approx(result["initial_kl"])
    assert result["final_kl"] == pytest.approx(result["initial_kl"])
    assert result["improvement_pct"] == pytest.approx(0.0)
    assert result["epochs"] == 2
    assert case.model.weight.item() == 2.0
    assert case.model.inference_logits is None
    assert len(case.state.rolled_back) == 1
    assert case.state.rolled_back[0] is case.state.snapshots[-1]
    assert not case.state.restored
    assert not any(event.endswith(":commit") for event in case.events)
    for extension in case.extensions:
        assert not extension.evaluation_states
        assert extension.restored_initial[0] is extension.initial_states[0]
    assert case.events.index("second:restore_initial") < case.events.index("first:restore_initial")
    assert case.events[-1] == "forward:eval"
    _assert_cleaned(case, TrainingOutcome.ROLLED_BACK)


@pytest.mark.parametrize("outer", [False, True], ids=["core", "global_ptq"])
@pytest.mark.parametrize(
    "failure",
    [
        "quant_snapshot",
        "extension_snapshot",
        "quant_restore",
        "extension_restore",
        "extension_commit",
    ],
)
def test_evaluation_errors_propagate_and_outer_entry_rolls_back(scenario, outer, failure):
    case = scenario(names=("first", "second"), failure=failure)
    with pytest.raises(RuntimeError) as caught:
        case.run(outer)
    assert caught.value is case.error
    _assert_cleaned(case, TrainingOutcome.FAILED)
    assert "quant:commit" not in case.events
    assert case.events.index("second:restore_initial") < case.events.index("first:restore_initial")
    assert case.events.index("second:cleanup") < case.events.index("first:cleanup")
    for extension in case.extensions:
        assert extension.restored_initial[0] is extension.initial_states[0]
    if failure.endswith("snapshot"):
        # Prepared evaluation state is unwound even when candidate capture fails.
        assert case.events.count("quant:resume") == 2
        assert case.events.count("first:resume") == 2
        assert case.events.count("second:resume") == 2
        assert "quant:restore" not in case.events
    if outer:
        assert len(case.state.rolled_back) == 1
        assert case.state.rolled_back[0] is case.state.snapshots[0]
        assert case.model.weight.item() == 2.0
        assert case.events.count("quant:cleanup") == 1
        assert case.events.index("first:cleanup") < case.events.index("quant:rollback")
        assert not case.model.training
        assert case.model.config.use_cache is True
        assert case.model.weight.device.type == "cpu"
        assert all(not parameter.requires_grad for parameter in case.model.parameters())
    else:
        # Core owns extensions; the public outer transaction owns quant rollback.
        assert not case.state.rolled_back
        assert "quant:cleanup" not in case.events


def test_unknown_quantization_training_method_raises_value_error():
    state = _QuantizationTrainingState("unknown-review-method", [], {})
    with pytest.raises(ValueError, match="Unsupported quantization training method"):
        state.setup(torch.device("cpu"))
