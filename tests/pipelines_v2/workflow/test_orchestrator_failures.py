"""Terminal run state, reuse fallback, and progress ordering at orchestrator failure boundaries."""
from __future__ import annotations

import contextlib
import logging
import shutil
import threading
from pathlib import Path

import pytest

from pipelines_v2.api import (
    Dataset, Example, FileCatalog, LabelMapSpec, LocalArtifactStore, LocalRunner,
    SpecValidationError, StepRef, WorkflowOrchestrator, WorkflowSpec, WorkflowStep,
)
from pipelines_v2.storage.finalization import payload_paths
from pipelines_v2.workflow import orchestrator as module
from pipelines_v2.workflow.progress import FileWorkflowProgressStore, WorkflowProgressSink

pytestmark = pytest.mark.integration_local


class RecordingRunner(LocalRunner):
    def run(self, spec, *, workflow_context=None, progress_callback=None):
        self.calls.append(workflow_context.step_name if workflow_context else spec.kind)
        return super().run(spec, workflow_context=workflow_context, progress_callback=progress_callback)


class BlockingRunner(LocalRunner):
    """Hold each step until the test releases it. The step returns no result."""

    def run(self, spec, *, workflow_context=None, progress_callback=None):
        self.calls.append(workflow_context.step_name)
        self.started.set()
        self.release.wait(timeout=30)
        return None


class RecordingSink(WorkflowProgressSink):
    def emit(self, event):
        super().emit(event)
        self.events.append(event)
        if self.on_event is not None:
            self.on_event(event)


@contextlib.contextmanager
def _workflow_log_records(level):
    """Collect workflow log records. Earlier CLI tests can disable propagation to the root logger."""
    records = []
    handler = logging.Handler(level=level)
    handler.emit = records.append
    logger = logging.getLogger('pipelines_v2.workflow')
    previous_level = logger.level
    logger.addHandler(handler)
    logger.setLevel(level)
    try:
        yield records
    finally:
        logger.removeHandler(handler)
        logger.setLevel(previous_level)


def _dataset():
    return Dataset.from_examples([
        Example(key='a', prompt='alpha', labels={'class': 'positive'}),
        Example(key='b', prompt='beta', labels={'class': 'negative'}),
    ], id='fixture-dataset')


def _chain(final_source_label='mapped'):
    return WorkflowSpec(name='failure-boundary', steps=(
        WorkflowStep(name='map', runner='local', spec=LabelMapSpec(
            source=_dataset().labels('class'), mapping={'positive': 1, 'negative': 0}, output_name='mapped')),
        WorkflowStep(name='remap', runner='local', spec=LabelMapSpec(
            source=StepRef('map').label(final_source_label), mapping={'1': 'yes', '0': 'no'}, output_name='final')),
    ))


def _independent():
    return WorkflowSpec(name='failure-boundary-independent', steps=tuple(
        WorkflowStep(name=name, runner='local', spec=LabelMapSpec(
            source=_dataset().labels('class'), mapping={'positive': 1, 'negative': 0}, output_name=name))
        for name in ('first', 'second')
    ))


@pytest.fixture
def harness(tmp_path):
    def build(runner_type=RecordingRunner, catalog_type=FileCatalog):
        catalog = catalog_type(tmp_path / 'catalog')
        runner = runner_type(artifacts=LocalArtifactStore(tmp_path / 'artifacts'), catalog=catalog)
        runner.calls = []
        progress = FileWorkflowProgressStore(root=tmp_path / 'catalog')
        sink = RecordingSink(store=progress)
        sink.events = []
        sink.on_event = None
        orchestrator = WorkflowOrchestrator(
            runners={'local': runner}, workflow_catalog=catalog, max_parallelism=1, progress_sink=sink)
        return runner, catalog, progress, sink, orchestrator
    return build


def _step_statuses(catalog, run_id):
    return {record.step_name: record.status for record in catalog.list_workflow_steps(run_id)}


# Fix 1: an exception that escapes the scheduling loop must leave a terminal run.

def test_scheduler_side_error_records_failed_run(harness):
    _, catalog, progress, _, orchestrator = harness()
    with pytest.raises(KeyError, match='mappedTYPO'):
        orchestrator.run(_chain('mappedTYPO'), new_run_id='wr_typo')
    run = catalog.load_workflow_run('wr_typo')
    assert run.status == 'failed'
    assert 'mappedTYPO' in run.error
    assert run.finished_at is not None
    assert _step_statuses(catalog, 'wr_typo') == {'map': 'completed'}
    snapshot = progress.load_run_snapshot('wr_typo')
    assert (snapshot['status'], snapshot['stage']) == ('failed', 'failed')
    assert 'mappedTYPO' in snapshot['message']
    assert [record.run_id for record in catalog.list_workflow_runs(status='failed')] == ['wr_typo']
    assert catalog.list_workflow_runs(status='running') == []


def test_interrupt_fails_run_and_in_flight_steps_and_cancels_queued_steps(harness, monkeypatch):
    runner, catalog, progress, sink, orchestrator = harness(runner_type=BlockingRunner)
    runner.started, runner.release = threading.Event(), threading.Event()

    def interrupt(futures, **kwargs):
        assert runner.started.wait(timeout=30)
        raise KeyboardInterrupt()

    def release_after_run_failure(event):
        # The run-level failed event follows the cancellation of the queued step.
        if event.step_name is None and event.status == 'failed':
            runner.release.set()

    monkeypatch.setattr(module, 'wait', interrupt)
    sink.on_event = release_after_run_failure
    with pytest.raises(KeyboardInterrupt):
        orchestrator.run(_independent(), new_run_id='wr_interrupt')

    # One worker: 'first' was running and 'second' was queued. The queued step must not start.
    assert runner.calls == ['first']
    run = catalog.load_workflow_run('wr_interrupt')
    assert run.status == 'failed'
    assert 'KeyboardInterrupt' in run.error
    assert _step_statuses(catalog, 'wr_interrupt') == {'first': 'failed', 'second': 'failed'}
    snapshot = progress.load_run_snapshot('wr_interrupt')
    assert (snapshot['status'], snapshot['stage']) == ('failed', 'failed')
    assert {name: (step['status'], step['stage']) for name, step in progress.load_step_snapshots('wr_interrupt').items()} == {
        'first': ('failed', 'failed'), 'second': ('failed', 'failed')}
    assert catalog.list_workflow_runs(status='running') == []


def test_failure_recording_errors_do_not_mask_the_original_exception(harness):
    class RejectingCatalog(FileCatalog):
        def record_workflow_run(self, record):
            if record.status == 'failed':
                raise RuntimeError('catalog is unavailable')
            return super().record_workflow_run(record)

    _, catalog, progress, sink, orchestrator = harness(catalog_type=RejectingCatalog)

    def reject_failed_events(event):
        if event.status == 'failed':
            raise RuntimeError('progress store is unavailable')

    sink.on_event = reject_failed_events
    with _workflow_log_records(logging.ERROR) as records:
        with pytest.raises(KeyError, match='mappedTYPO'):
            orchestrator.run(_chain('mappedTYPO'), new_run_id='wr_masked')
    messages = [record.getMessage() for record in records]
    assert any('could not record the failed workflow run' in message for message in messages)
    assert any('could not emit the failed workflow progress event' in message for message in messages)


def test_failed_step_keeps_the_normal_failure_path(harness):
    class FailingRunner(LocalRunner):
        def run(self, spec, *, workflow_context=None, progress_callback=None):
            self.calls.append(workflow_context.step_name)
            raise RuntimeError('runner failed')

    _, catalog, progress, sink, orchestrator = harness(runner_type=FailingRunner)
    with pytest.raises(RuntimeError, match='runner failed'):
        orchestrator.run(_chain(), new_run_id='wr_step_failure')
    assert catalog.load_workflow_run('wr_step_failure').error == 'runner failed'
    assert _step_statuses(catalog, 'wr_step_failure') == {'map': 'failed', 'remap': 'blocked'}
    # The abort path must not add a second run-level failed event.
    assert [event.stage for event in sink.events if event.step_name is None] == ['started', 'failed']


# Fix 2: a reuse candidate with an unusable payload must fall back to execution.

def _repeat(orchestrator, workflow, first, mode):
    if mode == 'resume':
        return orchestrator.run(workflow, resume_run_id=first.run_id)
    if mode == 'explicit':
        return orchestrator.run(workflow, reuse_from_run_id=first.run_id)
    return orchestrator.run(workflow, reuse_completed=True)


@pytest.mark.parametrize('mode', ['resume', 'explicit', 'latest'])
def test_missing_payload_rejects_candidate_and_executes_step(harness, mode):
    runner, catalog, _, _, orchestrator = harness()
    workflow = _chain()
    first = orchestrator.run(workflow)
    map_id = first.step('map').id
    shutil.rmtree(Path(runner.artifacts.root) / map_id)
    runner.calls.clear()
    with _workflow_log_records(logging.WARNING) as records:
        second = _repeat(orchestrator, workflow, first, mode)
    assert 'map' in runner.calls
    assert second.step('remap').label('final').resolve_values() == {'a': 'yes', 'b': 'no'}
    assert catalog.load_workflow_run(second.run_id).status == 'completed'
    assert set(_step_statuses(catalog, second.run_id).values()) <= {'completed', 'reused'}
    rejections = [record for record in records
                  if record.levelno == logging.WARNING and 'step reuse rejected' in record.getMessage()]
    assert rejections
    assert all('name=map' in record.getMessage() and map_id in record.getMessage() for record in rejections)


@pytest.mark.parametrize('mode', ['explicit', 'latest'])
def test_corrupt_payload_rejects_candidate_and_executes_step(harness, mode):
    runner, catalog, _, _, orchestrator = harness()
    workflow = _chain()
    first = orchestrator.run(workflow)
    Path(payload_paths(first.step('map').manifest().storage_refs)[0]).write_bytes(b'corrupt')
    runner.calls.clear()
    second = _repeat(orchestrator, workflow, first, mode)
    assert runner.calls == ['map', 'remap']
    assert second.step('map').id != first.step('map').id
    assert catalog.load_workflow_run(second.run_id).status == 'completed'


def test_payload_read_error_rejects_candidate_and_executes_step(harness, monkeypatch):
    runner, catalog, _, _, orchestrator = harness()
    workflow = _chain()
    first = orchestrator.run(workflow)
    original = module.validate_completion

    def unreadable(manifest, *, store, legacy_policy='reject'):
        if legacy_policy == 'read_only':
            raise PermissionError('payload is not readable')
        return original(manifest, store=store, legacy_policy=legacy_policy)

    monkeypatch.setattr(module, 'validate_completion', unreadable)
    runner.calls.clear()
    with _workflow_log_records(logging.WARNING) as records:
        second = orchestrator.run(workflow, reuse_completed=True)
    assert runner.calls == ['map', 'remap']
    assert catalog.load_workflow_run(second.run_id).status == 'completed'
    assert any(record.levelno == logging.WARNING and 'payload is not readable' in record.getMessage()
               for record in records)


# Fix 3: a rejected invocation must not rewrite the progress snapshot of an existing run.

def test_rejected_run_id_does_not_rewrite_progress_of_finished_run(harness):
    _, catalog, progress, sink, orchestrator = harness()
    workflow = _chain()
    orchestrator.run(workflow, new_run_id='wr_done')
    assert [event.stage for event in sink.events if event.step_name is None] == ['started', 'completed']
    before = progress.load_run_snapshot('wr_done')
    sink.events.clear()
    with pytest.raises(SpecValidationError, match='already exists'):
        orchestrator.run(workflow, new_run_id='wr_done')
    assert sink.events == []
    assert progress.load_run_snapshot('wr_done') == before
    assert catalog.load_workflow_run('wr_done').status == 'completed'


def test_rejected_resume_emits_no_started_event(harness):
    _, catalog, progress, sink, orchestrator = harness()
    orchestrator.run(_chain(), new_run_id='wr_done')
    before = progress.load_run_snapshot('wr_done')
    sink.events.clear()
    with pytest.raises(SpecValidationError, match='Unknown workflow run id'):
        orchestrator.run(_chain(), resume_run_id='wr_unknown')
    with pytest.raises(SpecValidationError, match='current workflow hash'):
        orchestrator.run(_independent(), resume_run_id='wr_done')
    assert sink.events == []
    assert progress.load_run_snapshot('wr_unknown') is None
    assert progress.load_run_snapshot('wr_done') == before


def test_valid_resume_emits_started_event_first(harness):
    _, _, _, sink, orchestrator = harness()
    workflow = _chain()
    first = orchestrator.run(workflow)
    sink.events.clear()
    orchestrator.run(workflow, resume_run_id=first.run_id)
    assert (sink.events[0].step_name, sink.events[0].status, sink.events[0].stage) == (None, 'running', 'started')
