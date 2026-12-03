"""Regression tests: a dataset must hold the same examples on every read path."""
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
import hashlib
import json
import logging
import sys
import time
import types
from uuid import UUID

import pytest

from pipelines_v2.core.provenance import example_content_hash
from pipelines_v2.data.datasets import Dataset, Example, prompt_hash
from pipelines_v2.data.sources import (
    InMemorySource, PostgresSource, _postgres_dataset_query, _postgres_label_query,
)

QUERY = dict(table='public.examples', sql=None, example_key_column='example_id', prompt_hash_column='prompt_hash')
FETCH = dict(table='public.examples', prompt_column='prompt', example_key_column='example_id')


def dataset_query(**overrides):
    kwargs = dict(QUERY, prompt_column='prompt', label_columns=('label',), case_columns=(), case_key_column=None,
                  metadata_columns=(), limit=None, execution_shard=None)
    return _postgres_dataset_query(**{**kwargs, **overrides})


def label_query(**overrides):
    return _postgres_label_query(**{**dict(QUERY, label_name='label', limit=None, execution_shard=None), **overrides})


class FakePostgres:
    """Answer the dataset queries from rows in arbitrary table order."""

    def __init__(self, rows, monkeypatch):
        self.rows, self.queries = list(rows), []
        fake = types.ModuleType('psycopg'); fake.connect = lambda *args, **kwargs: self
        row_module = types.ModuleType('psycopg.rows'); row_module.dict_row = object()
        monkeypatch.setitem(sys.modules, 'psycopg', fake)
        monkeypatch.setitem(sys.modules, 'psycopg.rows', row_module)

    def __enter__(self): return self
    def __exit__(self, *args): pass
    def fetchall(self): return self.result

    def execute(self, query, params):
        self.queries.append((query, list(params)))
        if ' IS NULL ' in query:
            self.result = [row for row in self.rows if row['example_id'] is None][:1]
            return self
        assert ' ORDER BY src."example_id"' in query and 'OFFSET' not in query
        params = list(params)
        limit = params.pop() if query.endswith(' LIMIT %s') else None
        after_key = params.pop() if 'src."example_id" > %s' in query else None
        rows = sorted((row for row in self.rows if row['example_id'] is not None), key=lambda row: row['example_id'])
        rows = [row for row in rows if after_key is None or row['example_id'] > after_key]
        self.result = rows[:limit]
        return self


def rows_in_table_order(count):
    order = [(index * 7) % count for index in range(count)]
    return [{'example_id': f'k{index:03d}', 'prompt': f'p{index}', 'label': index % 2} for index in order]


# A. Postgres LIMIT and paging.

@pytest.mark.parametrize('limit', [None, 5])
@pytest.mark.parametrize('shard', [None, {'index': 1, 'count': 4}])
def test_postgres_dataset_and_label_queries_share_one_key_order(limit, shard):
    dataset, labels = dataset_query(limit=limit, execution_shard=shard), label_query(limit=limit, execution_shard=shard)
    suffix = ' ORDER BY src."example_id"' + (' LIMIT %s' if limit else '')
    assert dataset.sql.endswith(suffix) and labels.sql.endswith(suffix)
    assert dataset.sql.split(' AS src', 1)[1] == labels.sql.split(' AS src', 1)[1]
    assert dataset.params == labels.params == [*([4, 1] if shard else []), *([5] if limit else [])]


def test_postgres_keyset_page_query_filters_after_the_last_key():
    page = dataset_query(limit=3, execution_shard={'index': 1, 'count': 4}, after_key='k010')
    assert page.sql.endswith(' = %s AND src."example_id" > %s ORDER BY src."example_id" LIMIT %s')
    assert page.params == [4, 1, 'k010', 3]
    assert dataset_query(limit=3, after_key=0).params == [0, 3]
    with pytest.raises(ValueError, match='Invalid SQL identifier'):
        dataset_query(example_key_column='example_id; DROP TABLE x')


@pytest.mark.parametrize('limit,batch_size', [(None, 4), (10, 4), (8, 4), (10, 50), (0, 4), (25, 7)])
def test_postgres_stream_fetch_and_labels_select_the_same_rows(monkeypatch, limit, batch_size):
    database = FakePostgres(rows_in_table_order(23), monkeypatch)
    source = PostgresSource(url='postgresql://fixture/db')
    kwargs = dict(FETCH, label_columns=('label',), limit=limit)
    expected = [f'k{index:03d}' for index in range(23)][:limit]
    fetched = source.fetch_dataset(**kwargs)
    batches = list(source.iter_dataset_batches(batch_size=batch_size, **kwargs))
    streamed = [key for batch in batches for key in batch.example_keys()]
    assert fetched.example_keys() == streamed == list(source.fetch_label_values(label_name='label', **kwargs)) == expected
    assert all(0 < len(batch.examples) <= batch_size for batch in batches)


def test_postgres_stream_stops_without_an_empty_page_query(monkeypatch):
    database = FakePostgres(rows_in_table_order(8), monkeypatch)
    batches = list(PostgresSource(url='postgresql://fixture/db').iter_dataset_batches(batch_size=4, **FETCH))
    assert [len(batch.examples) for batch in batches] == [4, 4]
    assert [params for query, params in database.queries if ' IS NULL ' not in query] == [[5], ['k003', 5]]


def test_postgres_stream_rejects_keys_that_keyset_paging_would_skip(monkeypatch):
    source = PostgresSource(url='postgresql://fixture/db')
    rows = rows_in_table_order(6)
    FakePostgres([*rows, dict(rows[0], prompt='other')], monkeypatch)
    for batch_size in (1, 2, 3, 10):
        with pytest.raises(ValueError, match=r"Duplicate example keys: \['k000'\]"):
            list(source.iter_dataset_batches(batch_size=batch_size, **FETCH))
    database = FakePostgres([*rows, {'example_id': None, 'prompt': 'p', 'label': 0}], monkeypatch)
    with pytest.raises(ValueError, match="'example_id' holds NULL"):
        list(source.iter_dataset_batches(batch_size=2, **FETCH))
    assert len(database.queries) == 1


# B. JSON-safe record values.

def test_from_records_makes_postgres_values_json_safe():
    record = {
        'example_id': UUID('11111111-2222-3333-4444-555555555555'), 'prompt': 'hello',
        'pnl': Decimal('1.5'), 'tenth': Decimal('0.10'), 'whole': Decimal('3'),
        'precise': Decimal('0.12345678901234567890123'), 'huge': Decimal('1E+400'),
        'utc': datetime(2026, 1, 2, 3, 4, 5, tzinfo=timezone.utc),
        'tokyo': datetime(2026, 1, 2, 12, 4, 5, tzinfo=timezone(timedelta(hours=9))),
        'naive': datetime(2026, 1, 2, 3, 4, 5), 'day': date(2026, 1, 2),
        'uid': UUID('11111111-2222-3333-4444-555555555556'),
        'nested': {'amounts': [Decimal('2.5'), None], 'at': (date(2026, 1, 2),)},
    }
    columns = tuple(name for name in record if name not in {'example_id', 'prompt'})
    example = Dataset.from_records([record], label_columns=columns, metadata_columns=columns, case_columns=('uid', 'pnl')).examples[0]
    expected = {
        'pnl': 1.5, 'tenth': 0.1, 'whole': 3.0, 'precise': '0.12345678901234567890123', 'huge': '1E+400',
        'utc': '2026-01-02T03:04:05+00:00', 'tokyo': '2026-01-02T03:04:05+00:00', 'naive': '2026-01-02T03:04:05',
        'day': '2026-01-02', 'uid': '11111111-2222-3333-4444-555555555556',
        'nested': {'amounts': [2.5, None], 'at': ('2026-01-02',)},
    }
    assert example.key == '11111111-2222-3333-4444-555555555555'
    assert dict(example.labels) == dict(example.metadata) == expected
    assert [type(example.labels[name]) for name in ('pnl', 'tenth', 'whole', 'precise')] == [float, float, float, str]
    assert dict(example.cases) == {'uid': expected['uid'], 'pnl': 1.5}
    assert len(example_content_hash(example)) == 64
    json.dumps(example.to_dict(), allow_nan=False)


def test_from_records_keeps_values_and_hashes_that_already_worked():
    values = {'text': 'a', 'count': 3, 'flag': True, 'none': None, 'score': 0.25, 'big': 2**70,
              'nested': {'items': [1, 'b', False, None, 1.5, {'deep': [2]}], 'pair': (1, 2)}}
    columns = tuple(values)
    example = Dataset.from_records([{'example_id': 'a', 'prompt': 'p', **values}], label_columns=columns,
                                   metadata_columns=columns, case_columns=('text', 'count')).examples[0]
    assert dict(example.labels) == dict(example.metadata) == values
    assert [type(example.labels[name]) for name in columns] == [type(value) for value in values.values()]
    assert isinstance(example.labels['nested']['pair'], tuple)
    projection = {'key': 'a', 'prompt': 'p', 'labels': values, 'cases': {'text': 'a', 'count': 3}, 'metadata': values}
    canonical = json.dumps(projection, sort_keys=True, separators=(',', ':'), allow_nan=False)
    assert example_content_hash(example) == hashlib.sha256(canonical.encode()).hexdigest()
    assert example_content_hash(example) == example_content_hash(
        Example(key='a', prompt='p', labels=values, metadata=values, cases={'text': 'a', 'count': 3}))


@pytest.mark.parametrize('value', [float('nan'), float('inf'), -float('inf'), Decimal('NaN'), Decimal('Infinity'),
                                   {'inner': [1.0, float('nan')]}])
@pytest.mark.parametrize('role', ['label_columns', 'metadata_columns', 'case_columns'])
def test_from_records_rejects_non_finite_values_with_column_and_key(value, role):
    records = [{'example_id': 'ok', 'prompt': 'p', 'score': 1.0}, {'example_id': 'row-7', 'prompt': 'p', 'score': value}]
    with pytest.raises(ValueError, match=r"Column 'score' of example 'row-7' holds the non-finite value"):
        Dataset.from_records(records, **{role: ('score',)})


def test_postgres_label_values_match_dataset_labels(monkeypatch):
    stamp = datetime(2026, 1, 2, 12, 4, 5, tzinfo=timezone(timedelta(hours=9)))
    FakePostgres([{'example_id': 2, 'prompt': 'p', 'label': Decimal('0.1')},
                  {'example_id': 1, 'prompt': 'p', 'label': stamp}], monkeypatch)
    source = PostgresSource(url='postgresql://fixture/db')
    labels = source.fetch_label_values(label_name='label', **FETCH)
    assert labels == {'1': '2026-01-02T03:04:05+00:00', '2': 0.1}
    assert labels == dict(source.fetch_dataset(label_columns=('label',), **FETCH).labels('label').values)
    FakePostgres([{'example_id': 'row-7', 'prompt': 'p', 'label': float('nan')}], monkeypatch)
    with pytest.raises(ValueError, match="Column 'label' of example 'row-7'"):
        source.fetch_label_values(label_name='label', **FETCH)


# C. Duplicate-key check.

def test_duplicate_key_check_is_linear_and_names_each_duplicate():
    examples = [Example(key=f'k{index}', prompt='p', prompt_hash='h') for index in range(60_000)]
    start = time.perf_counter()
    dataset = Dataset.from_examples(examples)
    assert time.perf_counter() - start < 5.0  # The quadratic check needed about 18 s.
    assert len(dataset.examples) == 60_000
    repeated = [Example(key=key, prompt='p') for key in ('b', 'a', 'c', 'a', 'b', 'a')]
    with pytest.raises(ValueError, match=r"^Duplicate example keys: \['a', 'b'\]$"):
        Dataset.from_examples(repeated)


# D. Prompt coercion.

@pytest.mark.parametrize('text', ['[3, 1, 2]', '["red", "green"]', '[]', ' [1] ', '[{"content": "no role"}]',
                                  '[{"role": "user", "content": "hi"}, "tail"]', '{"role": "user"}', '[not json'])
def test_text_prompt_that_looks_like_json_stays_text(text):
    example = Dataset.from_records([{'example_id': 'a', 'prompt': text}]).examples[0]
    assert example.prompt == text and example.prompt_hash == prompt_hash(text)
    worker = Dataset.from_dict(json.loads(json.dumps(Dataset.from_examples([example]).to_dict()))).examples[0]
    assert worker.prompt == text and worker.prompt_hash == example.prompt_hash
    assert example_content_hash(worker) == example_content_hash(example)


def test_chat_prompts_round_trip_exactly():
    messages = [{'role': 'system', 'content': 'be brief'}, {'role': 'user', 'content': [{'type': 'text', 'text': 'hi'}]}]
    as_text = json.dumps(messages)
    from_text = Dataset.from_records([{'example_id': 'a', 'prompt': f'  {as_text}\n'}]).examples[0]
    from_list = Dataset.from_records([{'example_id': 'a', 'prompt': messages}]).examples[0]
    assert from_text.prompt == from_list.prompt == messages
    assert from_text.prompt_hash == from_list.prompt_hash == prompt_hash(messages)
    for example in (from_text, from_list):
        worker = Example.from_dict(json.loads(json.dumps(example.to_dict())))
        assert worker.prompt == messages and worker.prompt_hash == example.prompt_hash
        assert example_content_hash(worker) == example_content_hash(example)
    # An Example built with a string keeps the string on the worker; the hash is the hash of that string.
    literal = Example(key='b', prompt=as_text)
    worker = Example.from_dict(json.loads(json.dumps(literal.to_dict())))
    assert worker.prompt == as_text and worker.prompt_hash == prompt_hash(as_text)
    with pytest.raises(TypeError, match='Unsupported prompt value type'):
        Example.from_dict({'key': 'c', 'prompt': 3})


# E. Key selection and column names.

def test_select_compares_keys_as_strings_on_both_paths():
    records = [{'example_id': index, 'prompt': f'p{index}'} for index in (1, 2, 3)]
    materialized = Dataset.from_records(records)
    assert materialized.select(keys=[3, 1]).example_keys() == ['1', '3']
    assert materialized.select(keys=(key for key in ['2'])).example_keys() == ['2']
    assert materialized.select(keys=[]).example_keys() == []
    deferred = Dataset.from_source(source=InMemorySource.from_records(records), defer=True)
    selected = deferred.select(keys=[3, 1])
    assert selected.is_deferred and selected.selection['keys'] == ['3', '1']
    assert selected.resolve().example_keys() == materialized.select(keys=[3, 1]).example_keys()
    assert selected.select(keys=[1]).resolve().example_keys() == ['1']


def test_select_names_keys_that_match_no_example():
    records = [{'example_id': index, 'prompt': f'p{index}'} for index in (1, 2, 3)]
    materialized = Dataset.from_records(records)
    with pytest.raises(KeyError, match=r"Dataset\.select keys match no example: '4', 'x'"):
        materialized.select(keys=[1, 'x', 4])
    with pytest.raises(KeyError, match="and 5 more"):
        materialized.select(keys=range(100, 125))
    deferred = Dataset.from_source(source=InMemorySource.from_records(records), defer=True)
    with pytest.raises(KeyError, match=r"match no example: '9'"):
        deferred.select(keys=[1, 9]).resolve()
    with pytest.raises(KeyError, match=r"match no example: '2'"):
        deferred.select(keys=[1, 3]).select(keys=[2])


def test_shard_resolution_keeps_only_the_selected_keys_of_that_shard(monkeypatch):
    import pipelines_v2.data.sources as sources
    shard_rows = Dataset.from_records([{'example_id': 'a', 'prompt': 'p'}, {'example_id': 'c', 'prompt': 'q'}])

    class ShardSource:
        def fetch_dataset(self, **kwargs): return shard_rows

    monkeypatch.setattr(sources, 'source_from_dict', lambda payload: ShardSource())
    fetch = dict(FETCH, prompt_hash_column='prompt_hash')
    selection = {'keys': ['a', 'b']}
    source = {'kind': 'postgres', 'url_env_var': 'XENON_FIXTURE_DATABASE_URL'}
    shard = Dataset(source=source, fetch={**fetch, 'execution_shard': {'index': 0, 'count': 2}}, selection=selection)
    assert shard.resolve().example_keys() == ['a']
    with pytest.raises(KeyError, match=r"match no example: 'b'"):
        Dataset(source=source, fetch=fetch, selection=selection).resolve()


@pytest.mark.parametrize('role,name,field', [('label_columns', 'Label', 'labels'), ('metadata_columns', 'Metadata', 'metadata')])
def test_from_records_rejects_a_column_that_no_record_has(role, name, field):
    records = [{'example_id': 1, 'prompt': 'x', 'label': 'a'}, {'example_id': 2, 'prompt': 'y', 'label': None}]
    message = rf"{name} column 'lable' is not in any record\. Available columns: \['example_id', 'label', 'prompt'\]"
    with pytest.raises(ValueError, match=message):
        Dataset.from_records(records, **{role: ('label', 'lable')})
    with pytest.raises(ValueError, match=message):
        InMemorySource.from_records(records).fetch_dataset(**{role: ('lable',)})
    # A column that is present with a null value is not an error.
    present = Dataset.from_records(records, **{role: ('label',)})
    assert [dict(getattr(example, field)) for example in present.examples] == [{'label': 'a'}, {'label': None}]
    assert Dataset.from_records([], **{role: ('lable',)}).examples == ()


def test_from_records_fills_none_and_warns_when_only_some_records_have_a_column(caplog):
    records = [{'example_id': 1, 'prompt': 'x', 'label': 'a', 'note': 'n'}, {'example_id': 2, 'prompt': 'y'}]
    with caplog.at_level(logging.WARNING, logger='pipelines_v2.data.datasets'):
        dataset = Dataset.from_records(records, label_columns=('label',), metadata_columns=('note',))
    assert dict(dataset.labels('label').values) == {'1': 'a', '2': None}
    assert [dict(example.metadata) for example in dataset.examples] == [{'note': 'n'}, {'note': None}]
    assert [record.getMessage() for record in caplog.records] == [
        "Label column 'label' is absent from 1 of 2 records; those examples get None",
        "Metadata column 'note' is absent from 1 of 2 records; those examples get None",
    ]
