"""CPU regressions for the distributed GlobalPTQ transaction boundary."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from onecomp import calibration
from onecomp.post_process import global_ptq_distributed as distributed
from onecomp.post_process._global_ptq import helpers
from onecomp.post_process._global_ptq import trainer as trainer_module
from onecomp.post_process.training_extension import TrainingExtension, TrainingOutcome

_RealTrainer = trainer_module._GlobalPTQTrainer


@pytest.fixture(autouse=True)
def cpu_only(monkeypatch):
    """Never discover or initialize a GPU, including on GPU-equipped hosts."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        yield


@pytest.fixture
def harness(monkeypatch, tmp_path):
    import transformers

    monkeypatch.setattr(
        transformers, "TrainingArguments", lambda **kwargs: SimpleNamespace(**kwargs)
    )
    monkeypatch.setattr(
        calibration,
        "prepare_calibration_dataset",
        lambda **kwargs: {"input_ids": torch.zeros((1, 4), dtype=torch.long)},
    )

    def make(model=None, **kwargs):
        if model is None:
            model = nn.Linear(1, 1, bias=False)
            model.weight.data.fill_(1.0)
            monkeypatch.setattr(helpers, "detect_quantization_method", lambda model: ("gptq", []))
        model.config = SimpleNamespace(use_cache=True)
        process = distributed.GlobalPTQDistributed(
            w_distill=0.0,
            w_ntp=1.0,
            bf16=False,
            use_gradient_checkpointing=False,
            output_dir=str(tmp_path),
            **kwargs,
        )
        return model, process, SimpleNamespace(load_tokenizer=lambda: object())

    return make


def assert_clean(model):
    assert not model.training
    assert model.config.use_cache is True
    assert all(not parameter.requires_grad for parameter in model.parameters())
    assert all(parameter.device.type == "cpu" for parameter in model.parameters())


class RecordingState:
    method = "gptq"
    module_states = ()

    def __init__(self, model, events, *, fail=None, none_snapshot=False, cleanup_fails=False):
        self.model = model
        self.events = events
        self.fail = fail
        self.none_snapshot = none_snapshot
        self.cleanup_fails = cleanup_fails

    def snapshot(self):
        self.events.append("snapshot")
        if self.fail == "snapshot":
            raise RuntimeError("snapshot failed")
        self.initial = self.model.weight.detach().clone()
        return None if self.none_snapshot else self.initial

    def setup(self, device, *, ste_k=2.0):
        assert device.type == "cpu"
        self.events.append("setup")
        if self.fail == "setup":
            self.model.weight.data.fill_(99.0)
            raise RuntimeError("setup failed")
        return [self.model.weight], []

    def update_parameter_groups(self, groups):
        self.events.append("groups")
        if self.fail == "groups":
            self.model.weight.data.fill_(99.0)
            raise RuntimeError("groups failed")
        return groups

    def prepare_evaluation(self, **kwargs):
        self.events.append("prepare")

    def resume_training(self):
        self.events.append("resume")

    def rollback(self, snapshot):
        self.events.append("rollback")
        assert snapshot is (None if self.none_snapshot else self.initial)
        self.model.weight.data.copy_(self.initial)

    def commit(self):
        self.events.append("commit")

    def cleanup(self):
        self.events.append("cleanup")
        if self.cleanup_fails:
            raise RuntimeError("cleanup failed")


class StubTrainer:
    """Avoid Trainer infrastructure but exercise its real state transitions."""

    final_result = {"eval_loss": 2.0}
    train_error = None
    _prepare_evaluation_state = _RealTrainer._prepare_evaluation_state
    _resume_training_state = _RealTrainer._resume_training_state
    _commit_evaluation_state = _RealTrainer._commit_evaluation_state

    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)
        self.state = SimpleNamespace(log_history=[])

    def evaluate(self):
        return {"eval_loss": 1.0}

    def train(self):
        if self.train_error is not None:
            raise self.train_error
        return SimpleNamespace(training_loss=0.5)

    def evaluate_with_prepared_state(self):
        return self.final_result, self._prepare_evaluation_state()


@pytest.mark.parametrize("stage", ["setup", "groups"])
@pytest.mark.parametrize("none_snapshot", [False, True])
def test_partial_state_initialization_rolls_back_and_cleans(harness, stage, none_snapshot):
    events = []
    model, process, config = harness()
    state = RecordingState(model, events, fail=stage, none_snapshot=none_snapshot)
    process.training_state_factory = lambda default, modules: state

    with pytest.raises(RuntimeError, match=f"{stage} failed"):
        process._run(model, config)

    assert events == [
        "snapshot",
        "setup",
        *(["groups"] if stage == "groups" else []),
        "rollback",
        "cleanup",
    ]
    assert model.weight.item() == 1.0
    assert_clean(model)


@pytest.mark.parametrize("stage", ["move", "detect", "construct", "decorate", "snapshot"])
def test_failures_before_setup_still_finalize_model(monkeypatch, harness, stage):
    from onecomp.post_process._global_ptq import training_state

    events = []
    model, process, config = harness()
    state = RecordingState(model, events, fail="snapshot")

    def fail(*args, **kwargs):
        raise RuntimeError(f"{stage} failed")

    if stage == "move":
        monkeypatch.setattr(model, "to", fail)
    elif stage == "detect":
        calls = []

        def detect(model):
            calls.append(None)
            if len(calls) == 2:
                fail()
            return "gptq", []

        monkeypatch.setattr(helpers, "detect_quantization_method", detect)
    elif stage == "construct":
        monkeypatch.setattr(training_state, "_QuantizationTrainingState", fail)
    elif stage == "decorate":
        process.training_state_factory = fail
    else:
        process.training_state_factory = lambda default, modules: state

    with pytest.raises(RuntimeError, match=f"{stage} failed"):
        process._run(model, config)

    assert events == (["snapshot"] if stage == "snapshot" else [])
    assert_clean(model)


def test_controller_rejected_before_calibration_movement_or_state(monkeypatch, harness):
    class Controller(TrainingExtension):
        def controls_optimizer_step(self):
            return True

    model, process, config = harness(training_extension=Controller())
    model.train()

    def forbidden(*args, **kwargs):
        pytest.fail("unsupported controller must be rejected before any changes")

    monkeypatch.setattr(model, "to", forbidden)
    monkeypatch.setattr(calibration, "prepare_calibration_dataset", forbidden)
    process.training_state_factory = forbidden
    with pytest.raises(ValueError, match="Optimizer step controllers"):
        process._run(model, config)

    assert model.weight.item() == 1.0
    assert model.training
    assert model.weight.requires_grad
    assert model.config.use_cache is True


@pytest.mark.parametrize("final_loss", [2.0, float("nan")])
@pytest.mark.parametrize("with_extension", [False, True])
def test_real_dbf_final_rollback_is_terminal(monkeypatch, harness, final_loss, with_extension):
    from onecomp.post_process._global_ptq.dbf_adapter import find_dbf_modules
    from tests.onecomp.post_process.test_global_ptq_dbf_adapter import _TinyDBFModel

    events = []
    model = _TinyDBFModel()
    initial = {name: tensor.clone() for name, tensor in model.state_dict().items()}
    inputs = torch.ones(2, 16)
    with torch.no_grad():
        expected_output = model(inputs).clone()
    modules = find_dbf_modules(model)

    class Extension(TrainingExtension):
        def resume_training(self, context):
            events.append("extension:resume")
            for name, module in modules:
                for attr in ("scaling0", "scaling2", "scaling4"):
                    getattr(module, attr).data.fill_(77.0)

        def cleanup(self, context, outcome):
            assert outcome is TrainingOutcome.ROLLED_BACK

    class Trainer(StubTrainer):
        final_result = {"eval_loss": final_loss}

        def train(self):
            for name, module in modules:
                for attr in ("scaling0", "scaling2", "scaling4"):
                    getattr(module, attr).data.fill_(3.0)
            return super().train()

        def _resume_training_state(self, prepared_extensions):
            events.append("trainer:resume")
            return super()._resume_training_state(prepared_extensions)

    def record_rollback(state, module_states):
        original = state.rollback

        def rollback(snapshot):
            events.append("rollback")
            # The real resume must have reattached float32 training parameters
            # before rollback; rollback must then overwrite their stale values.
            assert model.layer1.scaling0.dtype == torch.float32
            assert torch.all(model.layer1.scaling0 == (77.0 if with_extension else 3.0))
            original(snapshot)

        state.rollback = rollback
        return state

    monkeypatch.setattr(trainer_module, "_GlobalPTQTrainer", Trainer)
    model, process, config = harness(
        model=model,
        training_state_factory=record_rollback,
        training_extensions=(Extension(),) if with_extension else (),
    )
    assert process._run(model, config) == {"global_executed": True, "method": "dbf"}

    assert events == [
        "trainer:resume",
        *(["extension:resume"] if with_extension else []),
        "rollback",
    ]
    for name, tensor in model.state_dict().items():
        torch.testing.assert_close(tensor, initial[name], rtol=0, atol=0)
    torch.testing.assert_close(model(inputs), expected_output, rtol=0, atol=0)
    assert all(not hasattr(module, "_global_ptq_original_forward") for name, module in modules)
    assert_clean(model)


def test_partial_final_unwind_is_not_repeated(monkeypatch, harness):
    events = []
    model, process, config = harness()
    state = RecordingState(model, events)
    process.training_state_factory = lambda default, modules: state

    class Extension(TrainingExtension):
        def resume_training(self, context):
            events.append("extension:resume")
            raise RuntimeError("unwind failed")

        def cleanup(self, context, outcome):
            events.append("extension:cleanup")
            assert outcome is TrainingOutcome.FAILED

    process.training_extension = Extension()
    monkeypatch.setattr(trainer_module, "_GlobalPTQTrainer", StubTrainer)
    with pytest.raises(RuntimeError, match="unwind failed"):
        process._run(model, config)

    assert events == [
        "snapshot",
        "setup",
        "groups",
        "prepare",
        "resume",
        "extension:resume",
        "rollback",
        "cleanup",
        "extension:cleanup",
    ]
    assert_clean(model)


def test_commit_uses_commit_callback_without_extension_resume(monkeypatch, harness):
    events = []
    model, process, config = harness()
    process.training_state_factory = lambda default, modules: RecordingState(model, events)

    class Extension(TrainingExtension):
        def commit_evaluation(self, context):
            events.append("extension:commit")

        def resume_training(self, context):
            pytest.fail("accepted evaluation must not resume extension training")

        def cleanup(self, context, outcome):
            assert outcome is TrainingOutcome.COMMITTED

    class Trainer(StubTrainer):
        final_result = {"eval_loss": 0.5}

    process.training_extension = Extension()
    monkeypatch.setattr(trainer_module, "_GlobalPTQTrainer", Trainer)
    process._run(model, config)
    assert events == [
        "snapshot",
        "setup",
        "groups",
        "prepare",
        "resume",
        "extension:commit",
        "commit",
        "cleanup",
    ]
    assert_clean(model)


def test_primary_training_error_survives_all_cleanup_failures(monkeypatch, harness):
    events = []
    primary = RuntimeError("primary training failure")
    model, process, config = harness()
    state = RecordingState(model, events, none_snapshot=True, cleanup_fails=True)

    def rollback(snapshot):
        assert snapshot is None
        events.append("rollback")
        raise RuntimeError("rollback failed")

    state.rollback = rollback
    process.training_state_factory = lambda default, modules: state

    class Extension(TrainingExtension):
        def restore_state(self, context, snapshot):
            events.append("extension:restore")
            raise RuntimeError("extension restore failed")

        def cleanup(self, context, outcome):
            events.append("extension:cleanup")
            raise RuntimeError("extension cleanup failed")

    class Trainer(StubTrainer):
        train_error = primary

    def cache_failure():
        events.append("cache")
        raise RuntimeError("cache failed")

    def hook_cleanup():
        events.append("checkpointing")
        raise RuntimeError("checkpointing failed")

    process.training_extension = Extension()
    monkeypatch.setattr(trainer_module, "_GlobalPTQTrainer", Trainer)
    monkeypatch.setattr(torch.cuda, "empty_cache", cache_failure)
    monkeypatch.setattr(model, "gradient_checkpointing_disable", hook_cleanup, raising=False)
    monkeypatch.setattr(
        model, "disable_input_require_grads", lambda: events.append("input_grads"), raising=False
    )
    with pytest.raises(RuntimeError) as caught:
        process._run(model, config)

    assert caught.value is primary
    assert events == [
        "snapshot",
        "setup",
        "groups",
        "extension:restore",
        "rollback",
        "cleanup",
        "extension:cleanup",
        "cache",
        "checkpointing",
        "input_grads",
    ]
    assert_clean(model)


def test_final_result_error_is_not_masked_by_unwind_failure(monkeypatch, harness):
    events = []
    model, process, config = harness()
    process.training_state_factory = lambda default, modules: RecordingState(model, events)

    class Trainer(StubTrainer):
        final_result = {}

        def _resume_training_state(self, prepared_extensions):
            events.append("unwind")
            raise RuntimeError("secondary unwind failure")

    monkeypatch.setattr(trainer_module, "_GlobalPTQTrainer", Trainer)
    with pytest.raises(KeyError, match="eval_loss"):
        process._run(model, config)

    assert events == ["snapshot", "setup", "groups", "prepare", "unwind", "rollback", "cleanup"]
    assert_clean(model)


@pytest.mark.parametrize("primary_failure", [False, True])
@pytest.mark.parametrize("quantization_failure", [False, True])
def test_trainer_resume_attempts_all_callbacks_and_preserves_primary(
    primary_failure, quantization_failure
):
    events = []
    primary = RuntimeError("primary evaluation failure")
    quantization_error = RuntimeError("quantization resume failure")
    extension_error = RuntimeError("extension resume failure")

    def resume_quantization():
        events.append("quantization:resume")
        if quantization_failure:
            raise quantization_error

    class Extension(TrainingExtension):
        def __init__(self, name, error=None):
            self.name = name
            self.error = error

        def resume_training(self, context):
            events.append(f"{self.name}:resume")
            if self.error is not None:
                raise self.error

    trainer = SimpleNamespace(
        quantization_state=SimpleNamespace(resume_training=resume_quantization),
        training_context=object(),
    )
    extensions = (Extension("first"), Extension("second", extension_error))

    def unwind():
        try:
            if primary_failure:
                raise primary
        finally:
            _RealTrainer._resume_training_state(trainer, extensions)

    with pytest.raises(RuntimeError) as caught:
        unwind()

    expected = (
        primary
        if primary_failure
        else (quantization_error if quantization_failure else extension_error)
    )
    assert caught.value is expected
    assert events == ["quantization:resume", "second:resume", "first:resume"]


@pytest.mark.parametrize("fallback", [False, True], ids=["real-helper", "legacy-fallback"])
@pytest.mark.parametrize("failure", ["quantization", "third", "second", "first", "commit", None])
@pytest.mark.parametrize("resume_fails", [False, True])
def test_final_commit_owns_partial_unwind_and_outer_restoration(
    monkeypatch, harness, fallback, failure, resume_fails
):
    events = []
    primary = RuntimeError(f"primary {failure} failure")
    model, process, config = harness()

    class State(RecordingState):
        def resume_training(self):
            super().resume_training()
            if failure == "quantization":
                raise primary

        def commit(self):
            super().commit()
            if failure == "commit":
                raise primary

    class Extension(TrainingExtension):
        def __init__(self, name):
            self.name = name
            self.value = 1

        def snapshot_state(self, context):
            return self.value

        def prepare_evaluation(self, context):
            events.append(f"{self.name}:prepare")
            self.value = 7

        def commit_evaluation(self, context):
            events.append(f"{self.name}:commit")
            self.value = 9
            if failure == self.name:
                raise primary

        def resume_training(self, context):
            events.append(f"{self.name}:resume")
            self.value = 3
            if resume_fails:
                raise RuntimeError(f"secondary {self.name} resume failure")

        def restore_state(self, context, snapshot):
            events.append(f"{self.name}:restore")
            self.value = snapshot

        def cleanup(self, context, outcome):
            events.append(f"{self.name}:cleanup")
            expected = TrainingOutcome.FAILED if failure else TrainingOutcome.COMMITTED
            assert outcome is expected
            assert self.value == (1 if failure else 9)

    class Trainer(StubTrainer):
        final_result = {"eval_loss": 0.5}
        _commit_evaluation_state = None if fallback else _RealTrainer._commit_evaluation_state

        def train(self):
            model.weight.data.fill_(99.0)
            return super().train()

        def _resume_training_state(self, prepared_extensions):
            pytest.fail("outer finalization must not retry the commit helper's unwind")

    extensions = tuple(Extension(name) for name in ("first", "second", "third"))
    process.training_extensions = extensions
    process.training_state_factory = lambda default, modules: State(model, events)
    monkeypatch.setattr(trainer_module, "_GlobalPTQTrainer", Trainer)

    if failure:
        with pytest.raises(RuntimeError) as caught:
            process._run(model, config)
        assert caught.value is primary
    else:
        assert process._run(model, config) == {"global_executed": True, "method": "gptq"}

    expected = [
        "snapshot",
        "setup",
        "groups",
        "first:prepare",
        "second:prepare",
        "third:prepare",
        "prepare",
        "resume",
    ]
    reverse_names = ["third", "second", "first"]
    if failure == "quantization":
        pending_names = reverse_names
    elif failure in reverse_names:
        failed_index = reverse_names.index(failure)
        expected.extend(f"{name}:commit" for name in reverse_names[: failed_index + 1])
        pending_names = reverse_names[failed_index:]
    else:
        expected.extend(f"{name}:commit" for name in reverse_names)
        expected.append("commit")
        pending_names = []
    expected.extend(f"{name}:resume" for name in pending_names)
    if failure:
        expected.extend(f"{name}:restore" for name in reverse_names)
        expected.append("rollback")
    expected.append("cleanup")
    expected.extend(f"{name}:cleanup" for name in reverse_names)
    assert events == expected
    assert model.weight.item() == (1.0 if failure else 99.0)
    assert [extension.value for extension in extensions] == ([1] * 3 if failure else [9] * 3)
    assert_clean(model)
