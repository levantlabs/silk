"""SQLite storage for the independent Optimizer measurement format."""
import csv
import json
import os
import sqlite3
import tempfile
from contextlib import closing, contextmanager
from decimal import Decimal
from fractions import Fraction
from functools import lru_cache, partial
from pathlib import Path
from stat import S_ISREG

import numpy as np

from silk.db.identity import validate_structure_payload
from silk.db.migration import _publish_copy
from silk.db.schema import _columns, _table_names
from silk.exceptions import DatabaseError, DatabaseCompatibilityError, UnsupportedSchemaVersionError

_FORMAT = 'silk.optimizer-measurements'
_SCHEMA = """
CREATE TABLE search (
    singleton INTEGER PRIMARY KEY CHECK(singleton=1),
    format_id TEXT NOT NULL, schema_version INTEGER NOT NULL, metadata TEXT NOT NULL
);
CREATE TABLE structures (
    structure_scheme TEXT NOT NULL, structure_hash TEXT NOT NULL, data TEXT NOT NULL,
    PRIMARY KEY (structure_scheme, structure_hash)
);
CREATE TABLE runs (
    id INTEGER PRIMARY KEY, candidate_id INTEGER NOT NULL, test TEXT, identity TEXT NOT NULL,
    data TEXT NOT NULL, metrics TEXT NOT NULL, checks TEXT NOT NULL,
    waveform_status TEXT NOT NULL, waveform_error TEXT,
    structure_scheme TEXT, structure_hash TEXT,
    FOREIGN KEY (structure_scheme, structure_hash) REFERENCES structures,
    UNIQUE (candidate_id, identity)
);
CREATE INDEX runs_candidate ON runs(candidate_id, id);
CREATE INDEX runs_test ON runs(test, id);
"""
_INPUT_TAG = 'silk.optimizer.input'
_NUMPY_KINDS = frozenset('biufc')


@contextmanager
def _storage_errors(action):
    try:
        yield
    except (OSError, sqlite3.Error, TypeError, ValueError, OverflowError, KeyError, AttributeError) as exc:
        raise DatabaseError(f'Optimizer could not {action}: {exc}') from exc


def _encode_exact(value, *, path, active):
    from silk.circuit._spec_report_json import plain_data

    def tag(kind, *parts):
        return {_INPUT_TAG: [kind, *parts]}

    if isinstance(value, np.generic) and value.dtype.kind in _NUMPY_KINDS:
        return tag('numpy', value.dtype.str, value.tobytes().hex())
    if isinstance(value, Decimal):
        return tag('decimal', str(value))
    if isinstance(value, Fraction):
        return tag('fraction', value.numerator, value.denominator)
    if not isinstance(value, (dict, list, tuple)):
        return plain_data(value, path)
    if id(value) in active:
        raise ValueError(f'{path}: circular container')
    active.add(id(value))
    try:
        if isinstance(value, dict):
            data = {}
            for key, child in value.items():
                if not isinstance(key, str):
                    raise TypeError(f'{path}: mapping keys must be strings')
                data[key] = _encode_exact(child, path=f'{path}.{key}', active=active)
            return tag('mapping', data) if set(data) == {_INPUT_TAG} else data
        data = [_encode_exact(child, path=f'{path}[{index}]', active=active)
                for index, child in enumerate(value)]
        return tag('tuple', data) if isinstance(value, tuple) else data
    finally:
        active.remove(id(value))


def _decode_exact(value):
    if isinstance(value, list):
        return [_decode_exact(child) for child in value]
    if not isinstance(value, dict):
        return value
    if set(value) != {_INPUT_TAG}:
        return {key: _decode_exact(child) for key, child in value.items()}
    kind, *parts = value[_INPUT_TAG]
    if kind == 'tuple':
        return tuple(_decode_exact(parts[0]))
    if kind == 'mapping':
        return {key: _decode_exact(child) for key, child in parts[0].items()}
    if kind == 'decimal':
        return Decimal(*parts)
    if kind == 'fraction':
        return Fraction(*parts)
    if kind == 'numpy':
        dtype = np.dtype(parts[0])
        raw = bytes.fromhex(parts[1])
        if dtype.kind not in _NUMPY_KINDS or dtype.itemsize != len(raw):
            raise ValueError('Invalid NumPy scalar in Optimizer measurement database')
        return np.frombuffer(raw, dtype=dtype, count=1)[0]
    raise ValueError(f'Unknown Optimizer input tag {kind!r}')


def _dumps(value, *, path='$', exact=False):
    from silk._json_codec import encode_json
    from silk.circuit._spec_report_json import plain_data

    data = _encode_exact(value, path=path, active=set()) if exact else plain_data(value, path)
    return json.dumps(encode_json(data, complex_values=True),
                      allow_nan=False, separators=(',', ':'))


def _loads(value, *, exact=False):
    from silk._json_codec import decode_json
    from silk.circuit._spec_report_json import plain_data

    data = decode_json(plain_data(json.loads(value), wire=True), complex_values=True)
    return _decode_exact(data) if exact else data


def _file_identity(path):
    info = path.lstat()
    if not S_ISREG(info.st_mode):
        raise DatabaseError(f'Optimizer measurement destination is not a regular file: {path}')
    return info.st_dev, info.st_ino


def _connect(path, *, writable):
    mode = 'rw' if writable else 'ro'
    connection = sqlite3.connect(f'{Path(path).absolute().as_uri()}?mode={mode}', uri=True)
    if writable:
        connection.execute('PRAGMA synchronous = FULL')
        connection.execute('PRAGMA foreign_keys = ON')
    return connection


def _insert_structure(connection, structure):
    scheme, digest, payload = structure
    connection.execute('INSERT OR IGNORE INTO structures VALUES (?, ?, ?)',
                       (scheme, digest, _dumps(payload, exact=True)))


def _read_metadata(connection):
    try:
        tables = _table_names(connection)
        if 'search' not in tables or not {
                'singleton', 'format_id', 'schema_version', 'metadata'} <= _columns(connection, 'search'):
            raise DatabaseCompatibilityError('Expected a silk Optimizer measurement database.')
        records = connection.execute(
            'SELECT format_id, schema_version, metadata, singleton FROM search LIMIT 2').fetchall()
    except sqlite3.Error as exc:
        raise DatabaseCompatibilityError('Expected a silk Optimizer measurement database.') from exc
    if len(records) != 1 or records[0][0] != _FORMAT or records[0][3] != 1:
        raise DatabaseCompatibilityError('Expected a silk Optimizer measurement database.')
    _, version, value, _ = records[0]
    if version != 1:
        raise UnsupportedSchemaVersionError(f'Unsupported Optimizer measurement schema {version!r}.')
    required = {
        'runs': {'id', 'candidate_id', 'test', 'identity', 'data', 'metrics', 'checks',
                 'waveform_status', 'waveform_error', 'structure_scheme', 'structure_hash'},
        'structures': {'structure_scheme', 'structure_hash', 'data'},
    }
    for table, columns in required.items():
        if table not in tables or not columns <= _columns(connection, table):
            raise DatabaseCompatibilityError(f'Optimizer measurements have an invalid {table} table.')
    metadata = _loads(value, exact=True)
    if metadata['format_id'] != _FORMAT or metadata['schema_version'] != version:
        raise DatabaseCompatibilityError('Optimizer measurement metadata disagrees with the database.')
    return metadata


def _load_structure(connection, scheme, digest):
    from silk.db.identity import Fingerprint, STRUCTURE_FINGERPRINT_SCHEME, _require_fingerprint_scheme

    _require_fingerprint_scheme(Fingerprint(scheme, digest), STRUCTURE_FINGERPRINT_SCHEME)
    entry = connection.execute(
        'SELECT data FROM structures WHERE structure_scheme=? AND structure_hash=?',
        (scheme, digest)).fetchone()
    if entry is None:
        raise DatabaseCompatibilityError(f'Optimizer measurement structure is missing: {digest}')
    structure = _loads(entry[0], exact=True)
    validate_structure_payload(scheme, digest, structure)
    return structure


def _read_page(connection, metadata, *, after_id, limit, validate=None):
    load = lru_cache(maxsize=32)(partial(_load_structure, connection))
    for binding in metadata['bindings']:
        load(binding['starting_structure_scheme'], binding['starting_structure_hash'])
        if 'placement_structure_scheme' in binding:
            load(binding['placement_structure_scheme'], binding['placement_structure_hash'])
    rows = []
    for row_id, candidate, alias, data, metrics, checks, status, error, scheme, digest in connection.execute(
            'SELECT id, candidate_id, test, data, metrics, checks, waveform_status, waveform_error, '
            'structure_scheme, structure_hash FROM runs WHERE id > ? ORDER BY id LIMIT ?', (after_id, limit)):
        row = _loads(data, exact=True)
        row.update(id=row_id, candidate_id=candidate, test=alias, metrics=_loads(metrics),
                   checks=_loads(checks), waveform_status=status, waveform_error=error,
                   structure_scheme=scheme, structure_hash=digest)
        if row['structure_scheme'] is not None or row['structure_hash'] is not None:
            load(row['structure_scheme'], row['structure_hash'])
        if validate is not None:
            validate(metadata, row, load)
        rows.append(row)
    return rows


def read_runs(path, *, after_id, limit, validate=None):
    """Return a page of measurement rows in increasing integer ID order."""
    if type(after_id) is not int or type(limit) is not int:
        raise TypeError('after_id and limit must be integers.')
    if after_id < 0 or not 1 <= limit <= 10000:
        raise ValueError('after_id must be nonnegative and limit must be between 1 and 10000.')
    with _storage_errors('read measurements'), closing(_connect(path, writable=False)) as connection:
        connection.execute('BEGIN')
        metadata = _read_metadata(connection)
        return _read_page(connection, metadata, after_id=min(after_id, 2**63 - 1),
                          limit=limit, validate=validate)


_CSV_FIELDS = (
    'id', 'candidate_id', 'test', 'test_name', 'owner_path', 'report_key', 'key',
    'params', 'applied_params', 'variables', 'requested_conditions', 'operating_conditions',
    'backend', 'sample_index', 'seed', 'base_seed', 'variation', 'launched',
    'status', 'error', 'error_type', 'structure_scheme', 'structure_hash', 'structure_error',
    'waveform_status', 'waveform_error', 'metric_warnings', 'metric_errors', 'metrics_json', 'checks_json',
)


def export_runs(path, output_file, *, format, validate=None):
    """Export all measurements and failures to a new JSON or CSV file.

    CSV carries strict JSON in the metrics_json and checks_json cells.
    Providing an Optimizer checks the stored circuit binding before publication.
    """
    if format not in ('json', 'csv'):
        raise ValueError("format must be 'json' or 'csv'.")
    output = Path(output_file)
    if os.path.lexists(output):
        raise FileExistsError(output)
    with _storage_errors('export measurements'), closing(_connect(path, writable=False)) as connection:
        connection.execute('BEGIN')
        metadata = _read_metadata(connection)
        with tempfile.TemporaryDirectory(dir=output.parent) as folder:
            temporary = Path(folder) / 'measurements'
            with temporary.open('w', encoding='utf-8', newline='') as stream:
                if format == 'csv':
                    writer = csv.DictWriter(stream, fieldnames=_CSV_FIELDS)
                    writer.writeheader()
                else:
                    envelope = dict(metadata)
                    envelope['format'] = envelope.pop('format_id')
                    stream.write(_dumps(envelope, exact=True)[:-1] + ',"rows":[')
                after_id = 0
                while rows := _read_page(connection, metadata, after_id=after_id, limit=1000, validate=validate):
                    for row in rows:
                        if format == 'csv':
                            row['metrics_json'] = _dumps(row.pop('metrics'))
                            row['checks_json'] = _dumps(row.pop('checks'))
                            writer.writerow({key: _dumps(value, exact=True)
                                             if isinstance(value, (dict, list, tuple)) else value
                                             for key, value in row.items()})
                        else:
                            if after_id:
                                stream.write(',')
                            stream.write(_dumps(row, exact=True))
                        after_id = row['id']
                if format == 'json':
                    stream.write(']}\n')
            _publish_copy(temporary, output)


def validate_inputs(value, *, path):
    with _storage_errors('encode inputs'):
        _dumps(value, path=path, exact=True)


def create_search(path, *, metadata, structures, design_paths):
    """Initialize an exclusively created measurement database."""
    path = Path(path)
    with _storage_errors('create measurement database'):
        if any(path.resolve() == Path(design).resolve() for design in design_paths):
            raise DatabaseError(f'Optimizer measurement destination aliases a design database: {path}')
        metadata = dict(metadata, format_id=_FORMAT, schema_version=1)
        encoded = _dumps(metadata, exact=True)
        with path.open('xb') as stream:
            stat = os.fstat(stream.fileno())
            identity = stat.st_dev, stat.st_ino
        connection = None
        try:
            connection = _connect(path, writable=True)
            if _file_identity(path) != identity:
                raise DatabaseError(f'Optimizer measurement database was replaced: {path}')
            with connection:
                connection.executescript('BEGIN IMMEDIATE;\n' + _SCHEMA)
                connection.execute('INSERT INTO search VALUES (1, ?, ?, ?)', (_FORMAT, 1, encoded))
                for structure in structures:
                    _insert_structure(connection, structure)
        except BaseException:
            if connection is not None:
                connection.close()
            try:
                if _file_identity(path) == identity:
                    path.unlink()
            except (OSError, DatabaseError):
                pass
            raise
        return connection, identity


def open_search(path, *, identity, search_id):
    with _storage_errors('open measurement database'):
        if _file_identity(path) != identity:
            raise DatabaseError(f'Optimizer measurement database was replaced: {path}')
        connection = _connect(path, writable=True)
        try:
            if _file_identity(path) != identity or _read_metadata(connection)['search_id'] != search_id:
                raise DatabaseError(f'Optimizer measurement database was replaced: {path}')
        except BaseException:
            connection.close()
            raise
        return connection


def store_run(connection, row, *, structure):
    """Commit a complete run row together with its structure."""
    with _storage_errors('store run'):
        candidate, test = row['candidate_id'], row['test']
        identity = _dumps([test, row['owner_path'], row['report_key'], row['key']], exact=True)
        table_fields = {'candidate_id', 'test', 'waveform_status', 'waveform_error',
                        'structure_scheme', 'structure_hash'}
        data = {field: value for field, value in row.items() if field not in table_fields}
        metrics = _dumps(data.pop('metrics'), path='metrics')
        checks = _dumps(data.pop('checks'), path='checks')
        with connection:
            if structure is not None:
                _insert_structure(connection, structure)
            cursor = connection.execute(
                'INSERT INTO runs (candidate_id, test, identity, data, metrics, checks, '
                'waveform_status, waveform_error, structure_scheme, structure_hash) '
                'VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)',
                (candidate, test, identity, _dumps(data, exact=True), metrics, checks,
                 row['waveform_status'], row['waveform_error'], row['structure_scheme'], row['structure_hash']))
        return cursor.lastrowid


def set_waveform_status(connection, row_ids, *, status, error=None):
    with _storage_errors('record waveform cleanup'), connection:
        connection.executemany('UPDATE runs SET waveform_status=?, waveform_error=? WHERE id=?',
                               [(status, error, row_id) for row_id in row_ids])
