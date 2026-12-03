"""Read existing local mirrors without creating directories or another index."""
from pathlib import Path
import json
import os

# Discovery bounds. A record over MAX_RECORD_BYTES is skipped. The scan stops
# only at MAX_SCAN_ENTRIES run files or at MAX_SCAN_BYTES of record data.
MAX_SCAN_ENTRIES = 10001
MAX_RECORD_BYTES = 1024**2
MAX_SCAN_BYTES = 16 * 1024**2


class _ScanBudgetExhausted(Exception):
    pass


def local_catalog(root=None):
    from pipelines_v2.storage.local import FileCatalog
    from pipelines_v2.core.paths import pipelines_v2_catalog_root

    class ReadOnlyFileCatalog(FileCatalog):
        def list_workflow_runs(self, *, workflow_name=None, workflow_hash=None, status=None, limit=None):
            from pipelines_v2.workflow.records import WorkflowRunRecord
            # This is a bounded discovery window, not a new persisted index.
            # FileCatalog writes one small summary beside each run record. Read
            # the summary first: a run record can embed a materialized dataset.
            scan = {'scan_truncated': False, 'scan_files': 0, 'scan_bytes': 0,
                    'scan_skipped': 0, 'scan_payloads_omitted': 0}

            def read(path):
                """Return the record bytes, or None for a record over MAX_RECORD_BYTES."""
                with path.open('rb') as stream:
                    size = os.fstat(stream.fileno()).st_size
                    if size > MAX_RECORD_BYTES:
                        return None
                    if size > MAX_SCAN_BYTES - scan['scan_bytes']:
                        raise _ScanBudgetExhausted
                    data = stream.read(MAX_RECORD_BYTES + 1)
                if len(data) > MAX_RECORD_BYTES:
                    return None
                scan['scan_bytes'] += len(data)
                return data

            def summary_record(name):
                try:
                    summary = json.loads(read(self._workflow_run_summaries_root() / name) or b'null')
                    if summary['run_id'] != name[:-len('.json')]:
                        return None
                    return WorkflowRunRecord.from_dict({**summary, 'workflow_payload': {}})
                except (OSError, KeyError, TypeError, ValueError):
                    return None

            runs_root = self._workflow_runs_root()
            try:
                with os.scandir(runs_root) as entries:
                    names = [entry.name for entry in entries if entry.name.endswith('.json')]
            except FileNotFoundError:
                names = []
            found = []
            for name in names:
                # Count attempted files before filtering; a filter cannot widen the window.
                if scan['scan_files'] >= MAX_SCAN_ENTRIES:
                    scan['scan_truncated'] = True
                    break
                scan['scan_files'] += 1
                try:
                    record, has_payload = summary_record(name), False
                    if record is None:
                        data = read(runs_root / name)
                        if data is None:
                            scan['scan_skipped'] += 1
                            continue
                        record, has_payload = WorkflowRunRecord.from_dict(json.loads(data)), True
                except _ScanBudgetExhausted:
                    scan['scan_truncated'] = True
                    break
                if workflow_name is not None and record.workflow_name != workflow_name:
                    continue
                if workflow_hash is not None and record.workflow_hash != workflow_hash:
                    continue
                if status is not None and record.status != status:
                    continue
                found.append((record, has_payload))
            found.sort(key=lambda item: (item[0].started_at, item[0].run_id), reverse=True)
            if limit is not None:
                found = found[:limit]
            # A summary has no workflow payload. Add the payload from the run
            # record, newest run first, while the record and scan caps allow.
            records = []
            for record, has_payload in found:
                if not has_payload:
                    try:
                        data = read(runs_root / f'{record.run_id}.json')
                    except (OSError, _ScanBudgetExhausted):
                        data = None
                    if data is None:
                        scan['scan_payloads_omitted'] += 1
                    else:
                        record = WorkflowRunRecord.from_dict(json.loads(data))
                records.append(record)
            for key, value in scan.items():
                object.__setattr__(self, key, value)
            return records

        def _artifacts_root(self):
            return Path(self.root)

        def _workflow_runs_root(self):
            return Path(self.root) / 'workflow_runs'

        def _workflow_run_summaries_root(self):
            return Path(self.root) / 'workflow_run_summaries'

        def _workflow_steps_root(self, run_id):
            return Path(self.root) / 'workflow_steps' / run_id

    return ReadOnlyFileCatalog(Path(root).expanduser() if root else pipelines_v2_catalog_root())
