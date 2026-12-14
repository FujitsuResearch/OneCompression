"""CPU regressions for partially prepared GlobalPTQ evaluation state.

Copyright 2025-2026 Fujitsu Ltd.
"""

from types import SimpleNamespace

import pytest

from onecomp.post_process._global_ptq.extension_runtime import TrainingExtensionTransaction
from onecomp.post_process._global_ptq.trainer import _GlobalPTQTrainer
from onecomp.post_process.training_extension import TrainingExtension


class _Participant(TrainingExtension):
    def __init__(self, name, events, context, *, prepare_error=None, resume_error=None):
        self.name = name
        self.events = events
        self.context = context
        self.prepare_error = prepare_error
        self.resume_error = resume_error
        self.active = False

    def prepare_evaluation(self, context):
        assert context is self.context
        self.events.append(f"{self.name}:prepare")
        self.active = True
        if self.prepare_error is not None:
            raise self.prepare_error

    def resume_training(self, context):
        assert context is self.context
        self.events.append(f"{self.name}:resume")
        self.active = False
        if self.resume_error is not None:
            raise self.resume_error


class _QuantizationState(_Participant):
    def prepare_evaluation(self, *, materialize_dbf):
        assert materialize_dbf is True
        super().prepare_evaluation(self.context)

    def resume_training(self):
        super().resume_training(self.context)


def _case(backend):
    events = []
    context = object()
    extensions = tuple(_Participant(name, events, context) for name in ("a", "b", "c"))
    quantization = _QuantizationState("quant", events, context)
    if backend == "trainer":
        # Exercise the actual methods without initializing Trainer or a GPU.
        owner = object.__new__(_GlobalPTQTrainer)
        owner.training_context = context
        owner.training_extensions = extensions
        owner.quantization_state = quantization
        prepare = owner._prepare_evaluation_state
        resume = owner._resume_training_state
    else:
        owner = TrainingExtensionTransaction(extensions, context)
        owner.initialized.extend(extensions)
        prepare = owner.prepare_evaluation
        resume = owner.resume_training
    return SimpleNamespace(
        events=events,
        extensions=extensions,
        quantization=quantization,
        prepare=prepare,
        resume=resume,
    )


@pytest.mark.parametrize("backend", ["trainer", "transaction"])
@pytest.mark.parametrize("failure_index", [0, 1, 2])
@pytest.mark.parametrize("error_type", [RuntimeError, KeyboardInterrupt, SystemExit])
def test_partial_extension_prepare_unwinds_only_attempted(backend, failure_index, error_type):
    case = _case(backend)
    primary = error_type("partial extension prepare")
    case.extensions[failure_index].prepare_error = primary

    with pytest.raises(error_type) as caught:
        case.prepare()

    assert caught.value is primary
    attempted = case.extensions[: failure_index + 1]
    assert case.events == [f"{ext.name}:prepare" for ext in attempted] + [
        f"{ext.name}:resume" for ext in reversed(attempted)
    ]
    assert not any(ext.active for ext in case.extensions)
    assert not case.quantization.active


@pytest.mark.parametrize("backend", ["trainer", "transaction"])
@pytest.mark.parametrize("error_type", [RuntimeError, KeyboardInterrupt, SystemExit])
def test_extension_prepare_error_survives_all_unwind_errors(backend, error_type):
    case = _case(backend)
    primary = ValueError("primary prepare error")
    case.extensions[1].prepare_error = primary
    for extension in case.extensions[:2]:
        extension.resume_error = error_type(f"{extension.name} unwind error")

    with pytest.raises(ValueError) as caught:
        case.prepare()

    assert caught.value is primary
    assert case.events == ["a:prepare", "b:prepare", "b:resume", "a:resume"]
    assert not any(ext.active for ext in case.extensions)


@pytest.mark.parametrize("prepare_error_type", [RuntimeError, KeyboardInterrupt, SystemExit])
@pytest.mark.parametrize("unwind_error_type", [None, RuntimeError, KeyboardInterrupt, SystemExit])
def test_quant_prepare_failure_resumes_quant_then_reverse_extensions(
    prepare_error_type, unwind_error_type
):
    case = _case("trainer")
    primary = prepare_error_type("partial quantization prepare")
    case.quantization.prepare_error = primary
    if unwind_error_type is not None:
        for participant in (case.quantization, *case.extensions):
            participant.resume_error = unwind_error_type(f"{participant.name} unwind error")

    with pytest.raises(prepare_error_type) as caught:
        case.prepare()

    assert caught.value is primary
    assert case.events == [
        "a:prepare",
        "b:prepare",
        "c:prepare",
        "quant:prepare",
        "quant:resume",
        "c:resume",
        "b:resume",
        "a:resume",
    ]
    assert not case.quantization.active
    assert not any(ext.active for ext in case.extensions)


@pytest.mark.parametrize("backend", ["trainer", "transaction"])
@pytest.mark.parametrize("with_extensions", [False, True])
def test_successful_prepare_leaves_state_active_until_resume(backend, with_extensions):
    case = _case(backend)
    if not with_extensions:
        # Both callables are bound to their real lifecycle owner.
        owner = case.prepare.__self__
        if backend == "trainer":
            owner.training_extensions = ()
        else:
            owner.initialized.clear()
    expected_extensions = list(case.extensions) if with_extensions else []
    expected_prepare = [f"{ext.name}:prepare" for ext in expected_extensions]
    if backend == "trainer":
        expected_prepare.append("quant:prepare")

    prepared = case.prepare()

    assert prepared == expected_extensions
    assert case.events == expected_prepare
    assert all(ext.active for ext in expected_extensions)
    assert case.quantization.active is (backend == "trainer")

    case.resume(prepared)

    expected_resume = ["quant:resume"] if backend == "trainer" else []
    expected_resume.extend(f"{ext.name}:resume" for ext in reversed(expected_extensions))
    assert case.events == expected_prepare + expected_resume
    assert not case.quantization.active
    assert not any(ext.active for ext in case.extensions)


@pytest.mark.parametrize("error_type", [RuntimeError, KeyboardInterrupt, SystemExit])
def test_transaction_resume_without_primary_raises_first_after_all_callbacks(error_type):
    case = _case("transaction")
    prepared = case.prepare()
    first = error_type("first unwind error")
    case.extensions[2].resume_error = first
    case.extensions[1].resume_error = RuntimeError("later unwind error")

    with pytest.raises(error_type) as caught:
        case.resume(prepared)

    assert caught.value is first
    assert case.events[-3:] == ["c:resume", "b:resume", "a:resume"]
    assert not any(ext.active for ext in case.extensions)
