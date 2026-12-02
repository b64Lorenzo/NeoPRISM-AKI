"""Read operation episodes on the shared first-operation-relative minute clock."""
from __future__ import annotations

import csv
import math
import re
from collections.abc import Iterable
from dataclasses import dataclass, replace
from pathlib import Path

BOUNDARY_COLUMNS = (
    'operation_start_minutes', 'operation_end_minutes', 'postoperative_end_minutes',
)
REQUIRED_COLUMNS = {'patient_id', 'operation_id', *BOUNDARY_COLUMNS}


def _integer(raw: str, column: str, *, allow_zero: bool = False) -> int:
    pattern = r'0|[1-9][0-9]*' if allow_zero else r'[1-9][0-9]*'
    if re.fullmatch(pattern, raw or '') is None:
        raise ValueError(f'Invalid {column}: expected a canonical integer')
    return int(raw)


def _minutes(row: dict, column: str) -> float | None:
    raw = (row.get(column) or '').strip()
    if not raw:
        return None
    try:
        value = float(raw)
    except ValueError as exc:
        raise ValueError(f'Invalid {column}') from exc
    if not math.isfinite(value):
        raise ValueError(f'Non-finite {column}')
    return value


@dataclass(frozen=True)
class OperationWindow:
    operation_id: int
    start: float | None
    end: float | None
    postoperative_end: float | None
    provenance: str = 'operations'


def _load_summary(path: Path) -> dict[str, dict]:
    summary: dict[str, dict[str, str]] = {}
    if not path.exists():
        return summary
    with path.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        headers = reader.fieldnames or []
        if 'patient_id' not in headers or len(headers) != len(set(headers)):
            raise ValueError('summary.csv requires unique headers including patient_id')
        for row in reader:
            pid = (row['patient_id'] or '').strip()
            if not pid:
                raise ValueError('Missing patient_id in summary.csv')
            if pid in summary:
                raise ValueError('Duplicate patient_id in summary.csv')
            summary[pid] = row
    return summary


def load_operation_windows(
    input_dir: Path, patient_ids: Iterable[str],
) -> dict[str, tuple[OperationWindow, ...]]:
    """Return chronological operation windows, retaining exported operation IDs.

    An operation index is authoritative, even for patients with no index rows.
    Only older single-operation extracts may use scalar summary boundaries.
    """
    result: dict[str, list[OperationWindow]] = {pid: [] for pid in patient_ids}
    summary = _load_summary(input_dir / 'summary.csv')
    counts = {pid: _integer(row['operation_count'], 'operation_count', allow_zero=True)
              for pid, row in summary.items() if 'operation_count' in row}
    operations_path = input_dir / 'operations.csv'
    if not operations_path.exists():
        for pid, patient_windows in result.items():
            row = summary.get(pid)
            if row is None:
                continue
            count = counts.get(pid)
            if count is not None and count > 1:
                raise ValueError('operations.csv required when operation_count exceeds one')
            if count == 0:
                continue
            start, end, cap = (_minutes(row, column) for column in BOUNDARY_COLUMNS)
            if count == 1 or any(value is not None for value in (start, end, cap)):
                patient_windows.append(OperationWindow(1, start, end, cap, 'legacy_summary'))
    else:
        with operations_path.open(encoding='utf-8-sig', newline='') as stream:
            reader = csv.DictReader(stream)
            headers = reader.fieldnames or []
            if not REQUIRED_COLUMNS.issubset(headers) or len(headers) != len(set(headers)):
                raise ValueError('operations.csv requires unique patient, operation and boundary columns')
            for row in reader:
                if None in row or any(row[column] is None for column in REQUIRED_COLUMNS):
                    raise ValueError('Invalid record shape in operations.csv')
                pid = row['patient_id'].strip()
                if not pid:
                    raise ValueError('Missing patient_id in operations.csv')
                if pid not in result:
                    continue
                result[pid].append(OperationWindow(
                    _integer(row['operation_id'], 'operation_id'),
                    _minutes(row, 'operation_start_minutes'),
                    _minutes(row, 'operation_end_minutes'),
                    _minutes(row, 'postoperative_end_minutes'),
                ))
        for pid, windows in result.items():
            if pid in counts and counts[pid] != len(windows):
                raise ValueError('summary.csv operation_count does not match operations.csv rows')
    for windows in result.values():
        windows.sort(key=lambda window: window.operation_id)
        for index, window in enumerate(windows):
            if index and window.operation_id == windows[index - 1].operation_id:
                raise ValueError('Duplicate operation_id in operations.csv')
            if window.start is not None and window.end is not None and window.start >= window.end:
                raise ValueError('Operation start must precede operation end')
            if (window.end is not None and window.postoperative_end is not None
                    and window.postoperative_end < window.end):
                raise ValueError('Postoperative end must not precede operation end')
            if (window.start is not None and window.postoperative_end is not None
                    and window.postoperative_end < window.start):
                raise ValueError('Postoperative end must not precede operation start')
            if index == len(windows) - 1:
                continue
            if window.start is None or window.end is None:
                raise ValueError('Only the final operation may be incomplete')
            next_start = windows[index + 1].start
            if next_start is None:
                continue
            if window.end > next_start:
                raise ValueError('Operation IDs must follow nonoverlapping chronological windows')
            if window.postoperative_end is not None and window.postoperative_end > next_start:
                raise ValueError('Postoperative end must not exceed next operation start')
            if window.postoperative_end is None:
                windows[index] = replace(window, postoperative_end=next_start)
    return {pid: tuple(windows) for pid, windows in result.items()}
