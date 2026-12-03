import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

from pipelines_v2.evidence import EvidenceReader, ViewLimits


def fixture_reader(payload, *, kind='transform', limits=None, checksum=True):
    data = json.dumps(payload).encode()
    ref = {'store':'modal_volume', 'name':'must-not-open', 'path':'/data/result.json', 'format':'json', 'bytes':len(data)}
    completion = {'state':'complete', 'payloads':[{'path':ref['path'], 'sha256':hashlib.sha256(data).hexdigest()}]} if checksum else {}
    manifest = SimpleNamespace(provenance=lambda:None, metadata={'completion_v1':completion}, artifact_kind=kind, workflow_context={}, input_artifact_refs=(), storage_refs={'result':ref, 'features':{'path':'forbidden-activation-bank'}})
    calls = []
    def read(ref, cap):
        assert ref['path'] == '/data/result.json'
        calls.append((ref, cap))
        return data
    catalog = SimpleNamespace(load_artifact=lambda key:manifest)
    return EvidenceReader(catalog, limits=limits, read_json_bytes=read), calls, manifest


def test_metadata_never_reads_payload_and_summary_only_reads_declared_result():
    reader, calls, _ = fixture_reader({'summary':'ready'})
    assert not reader.artifact('a')['identity_complete']
    assert calls == []
    assert reader.artifact('a', include_result=True)['summary_checksum_verified']
    assert len(calls) == 1


@pytest.mark.parametrize('kind', ['capture', 'generation_run', 'patched_generation', 'diffusion_capture'])
def test_raw_model_artifacts_are_not_summaries(kind):
    reader, calls, _ = fixture_reader({}, kind=kind)
    with pytest.raises(ValueError, match='Raw captures'):
        reader.artifact('a', include_result=True)
    assert calls == []


def test_actual_and_cumulative_bytes_and_checksum():
    reader, calls, manifest = fixture_reader({'value':1}, limits=ViewLimits(result_bytes=20))
    reader.artifact('a', include_result=True)
    with pytest.raises(ValueError, match='remaining'):
        reader.artifact('b', include_result=True)
    assert len(calls) == 1
    reader, _, manifest = fixture_reader({})
    reader.read_json_bytes = lambda ref, cap:b'x'*100
    with pytest.raises(ValueError, match='actual byte budget'):
        reader.artifact('a', include_result=True)
    reader, _, manifest = fixture_reader({})
    manifest.metadata['completion_v1']['payloads'][0]['sha256'] = '0'*64
    with pytest.raises(ValueError, match='checksum'):
        reader.artifact('a', include_result=True)


@pytest.mark.parametrize('payload', [{'evidence':{'records':[{},{}]}}, {'graph':{'nodes':[{},{}]}}, {'cells':[{},{}]}, {'examples':[1,2]}, {'dossiers':[{'observations':{'top':[{'context_id':'a'}, {'context_id':'b'}]}}]}])
def test_panel_caps(payload):
    reader, _, _ = fixture_reader(payload, limits=ViewLimits(graph_nodes=1, images=1, examples=1))
    with pytest.raises(ValueError, match='cap'):
        reader.artifact('a', include_result=True)


def test_readonly_catalog_does_not_create_missing_paths(tmp_path):
    from pipelines_v2.evidence.catalog import local_catalog
    catalog = local_catalog(tmp_path/'absent')
    assert EvidenceReader(catalog).runs()['runs'] == []
    with pytest.raises(KeyError):
        EvidenceReader(catalog).run('missing')
    assert not (tmp_path/'absent').exists()


def test_cli_roundtrip_and_import_light(tmp_path):
    code = "import sys; from pipelines_v2.evidence import EvidenceReader; from pipelines_v2.evidence.cli import main; assert not any(k in sys.modules for k in ('torch','diffusers','transformers','modal')); raise SystemExit(main(sys.argv[1:]))"
    result = subprocess.run([sys.executable, '-c', code, '--catalog-root', str(tmp_path/'absent'), 'runs'], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)['runs'] == []
    assert not (tmp_path/'absent').exists()


def test_local_discovery_bounds_actual_deserializations_even_with_filters(tmp_path, monkeypatch):
    from pipelines_v2.evidence import catalog as catalog_module
    from pipelines_v2.evidence.catalog import local_catalog
    from pipelines_v2.workflow.records import WorkflowRunRecord
    root = tmp_path/'catalog'/'workflow_runs'
    root.mkdir(parents=True)
    for index in range(5):
        record = WorkflowRunRecord(str(index), 'bounded', 'hash', 'spec', {}, 'complete', str(index))
        (root/f'{index}.json').write_text(json.dumps(record.to_dict()))
    actual = WorkflowRunRecord.from_dict
    calls = []
    def counted(value):
        calls.append(value['run_id'])
        return actual(value)
    monkeypatch.setattr(WorkflowRunRecord, 'from_dict', counted)
    monkeypatch.setattr(catalog_module, 'MAX_SCAN_ENTRIES', 2)
    catalog = local_catalog(root.parent)
    assert catalog.list_workflow_runs(status='missing') == []
    assert len(calls) == 2 and catalog.scan_files == 2 and catalog.scan_truncated
    assert catalog.scan_bytes <= 16*1024**2


def _write_runs(root, payloads):
    """Write run records and their summaries with FileCatalog; started_at follows the given order."""
    from pipelines_v2.storage.local import FileCatalog
    from pipelines_v2.workflow.records import WorkflowRunRecord
    catalog = FileCatalog(root)
    for index, (run_id, payload) in enumerate(payloads):
        catalog.record_workflow_run(WorkflowRunRecord(
            run_id, 'study', 'hash', 'spec', payload, 'completed', f'2026-01-0{index + 1}T00:00:00+00:00'))


def test_local_discovery_skips_oversized_record_without_summary(tmp_path):
    from pipelines_v2.evidence.catalog import local_catalog
    _write_runs(tmp_path, [('small_a', {}), ('small_b', {})])
    (tmp_path/'workflow_runs'/'large.json').write_bytes(b' '*(1024**2+10))
    for path in (tmp_path/'workflow_run_summaries').iterdir():
        path.unlink()
    (tmp_path/'workflow_run_summaries').rmdir()
    result = EvidenceReader(local_catalog(tmp_path)).runs()
    assert [run['run_id'] for run in result['runs']] == ['small_b', 'small_a']
    assert result['scan_skipped'] == 1 and not result['scan_truncated']
    assert result['scan_files'] == 3 and result['scan_bytes'] < 1024**2
    assert not (tmp_path/'workflow_run_summaries').exists()


def test_local_discovery_lists_oversized_runs_from_summaries_newest_first(tmp_path):
    from pipelines_v2.evidence.catalog import local_catalog
    steps = {'steps': [{'name': 'report', 'spec': {'kind': 'report'}}]}
    embedded = {'steps': [{'name': 'capture', 'spec': {'kind': 'capture', 'dataset': 'x'*(1024**2)}}]}
    # Directory order and start order differ; the oversized record is the newest run.
    _write_runs(tmp_path, [('run_z', steps), ('run_m', {}), ('run_a', steps), ('run_big', embedded)])
    assert (tmp_path/'workflow_runs'/'run_big.json').stat().st_size > 1024**2
    reader = EvidenceReader(local_catalog(tmp_path))
    result = reader.runs(limit=3)
    assert [run['run_id'] for run in result['runs']] == ['run_big', 'run_a', 'run_m']
    assert result['next_offset'] == 3 and not result['scan_truncated']
    assert result['scan_files'] == 4 and result['scan_skipped'] == 0
    assert result['scan_payloads_omitted'] == 1 and result['scan_bytes'] < 1024**2
    assert [run['run_id'] for run in reader.runs(operation='report')['runs']] == ['run_a', 'run_z']
    assert reader.runs(operation='capture')['runs'] == []
    assert reader.catalog.list_workflow_runs(limit=1)[0].run_id == 'run_big'


def test_local_discovery_scan_byte_cap_omits_payloads_before_it_truncates(tmp_path, monkeypatch):
    from pipelines_v2.evidence import catalog as catalog_module
    from pipelines_v2.evidence.catalog import local_catalog
    steps = {'steps': [{'name': 'report', 'spec': {'kind': 'report'}}]}
    _write_runs(tmp_path, [(f'run_{index}', steps) for index in range(4)])
    summaries = sum(path.stat().st_size for path in (tmp_path/'workflow_run_summaries').iterdir())
    record = (tmp_path/'workflow_runs'/'run_3.json').stat().st_size
    monkeypatch.setattr(catalog_module, 'MAX_SCAN_BYTES', summaries + record)
    catalog = local_catalog(tmp_path)
    runs = catalog.list_workflow_runs()
    assert [run.run_id for run in runs] == ['run_3', 'run_2', 'run_1', 'run_0']
    assert [bool(run.workflow_payload) for run in runs] == [True, False, False, False]
    assert catalog.scan_payloads_omitted == 3 and not catalog.scan_truncated
    assert catalog.scan_bytes <= summaries + record
    monkeypatch.setattr(catalog_module, 'MAX_SCAN_BYTES', summaries - 1)
    assert len(catalog.list_workflow_runs()) == 3 and catalog.scan_truncated
