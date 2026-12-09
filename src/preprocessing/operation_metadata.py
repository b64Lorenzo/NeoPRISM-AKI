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
    """Parse an ASCII canonical operation ID or nonnegative detected count."""
    pattern = r'0|[1-9][0-9]*' if allow_zero else r'[1-9][0-9]*'
    if re.fullmatch(pattern, raw or '') is None:
        raise ValueError(f'Invalid {column}: expected a canonical integer')
    return int(raw)


def _minutes(row: dict, column: str) -> float | None:
    """Read an optional finite boundary without fabricating a missing value."""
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
    """An exported episode on a shared minute clock; unknowns stay unknown.

    A legacy finite cap does not establish an explicit transition. Status is
    ``explicit``, ``next_operation_start``, ``admission_end`` or ``unverified``.
    """
    operation_id: int
    start: float | None
    end: float | None
    postoperative_end: float | None
    provenance: str = 'operations'
    preoperative_start: float | None = None
    postoperative_transition: float | None = None
    transition_status: str = 'unverified'
    admission_start_minutes: float | None = None
    admission_end_minutes: float | None = None
    admission_status: str = 'unverified'


def _window(row: dict, operation_id: int, provenance: str = 'operations') -> OperationWindow:
    """Read legacy or extended boundaries while retaining their evidence."""
    transition = _minutes(row, 'postoperative_transition_minutes')
    status = (row.get('transition_status') or '').strip() or (
        'explicit' if transition is not None else 'unverified'
    )
    if status not in {'explicit', 'next_operation_start', 'admission_end', 'unverified'}:
        raise ValueError('Invalid transition_status')
    if (status == 'explicit') != (transition is not None):
        raise ValueError('Explicit transition_status requires postoperative_transition_minutes')
    cap = _minutes(row, 'postoperative_end_minutes')
    if status in {'next_operation_start', 'admission_end'} and cap is None:
        raise ValueError('Fallback transition_status requires postoperative_end_minutes')
    admission_start = _minutes(row, 'admission_start_minutes')
    admission_end = _minutes(row, 'admission_end_minutes')
    admission_status = (row.get('admission_status') or '').strip() or 'unverified'
    if admission_status not in {'verified', 'unverified'}:
        raise ValueError('Invalid admission_status')
    if admission_status == 'verified' and (admission_start is None or admission_end is None):
        raise ValueError('Verified admission requires admission start and end bounds')
    if admission_start is not None and admission_end is not None and admission_start >= admission_end:
        raise ValueError('Admission start must precede admission end')
    return OperationWindow(
        operation_id=operation_id,
        start=_minutes(row, 'operation_start_minutes'),
        end=_minutes(row, 'operation_end_minutes'),
        postoperative_end=cap if cap is not None else transition,
        provenance=provenance,
        preoperative_start=_minutes(row, 'preoperative_start_minutes'),
        postoperative_transition=transition,
        transition_status=status,
        admission_start_minutes=admission_start,
        admission_end_minutes=admission_end,
        admission_status=admission_status,
    )


def _validate_window(window: OperationWindow) -> None:
    """Reject contradictory local bounds without treating unknowns as infinity."""
    if window.start is not None and window.end is not None and window.start >= window.end:
        raise ValueError('Operation start must precede operation end')
    if (window.preoperative_start is not None and window.start is not None
            and window.preoperative_start > window.start):
        raise ValueError('Preoperative start must not exceed operation start')
    cap = window.postoperative_end
    if cap is not None:
        if window.end is not None and cap < window.end:
            raise ValueError('Postoperative end must not precede operation end')
        if window.start is not None and cap < window.start:
            raise ValueError('Postoperative end must not precede operation start')
    transition = window.postoperative_transition
    if transition is not None:
        if window.end is None or transition < window.end:
            raise ValueError('Postoperative transition requires a preceding operation end')
        if cap is not None and cap > transition:
            raise ValueError('Postoperative end must not exceed the explicit transition')
    if window.admission_status == 'verified':
        admission_start = window.admission_start_minutes
        admission_end = window.admission_end_minutes
        if admission_start is None or admission_end is None:
            raise ValueError('Verified admission requires admission start and end bounds')
        if window.start is not None and window.start < admission_start:
            raise ValueError('Operation starts before verified admission')
        if window.start is not None and window.start >= admission_end:
            raise ValueError('Operation starts after verified admission end')
        if window.end is not None and window.end > admission_end:
            raise ValueError('Operation ends after verified admission end')


def _load_summary(path: Path) -> dict[str, dict]:
    """Load unique patient summary rows, allowing older boundary schemas."""
    summary: dict[str, dict[str, str]] = {}
    if not path.exists():
        return summary
    with path.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        headers = reader.fieldnames or []
        if 'patient_id' not in headers or len(headers) != len(set(headers)):
            raise ValueError('summary.csv requires unique headers including patient_id')
        for row in reader:
            if None in row or any(value is None for value in row.values()):
                raise ValueError('Invalid record shape in summary.csv')
            pid = (row['patient_id'] or '').strip()
            if not pid:
                raise ValueError('Missing patient_id in summary.csv')
            if pid in summary:
                raise ValueError('Duplicate patient_id in summary.csv')
            summary[pid] = row
    return summary


def _selected_id(row: dict, *, summary_only: bool = False) -> int | None:
    """Validate selected identity without manufacturing operation one for a view."""
    raw = row.get('selected_operation_id') or ''
    selected = _integer(raw, 'selected_operation_id') if raw else None
    original = (
        _integer(row['original_operation_count'], 'original_operation_count', allow_zero=True)
        if 'original_operation_count' in row else None
    )
    if original is not None and selected is not None and selected > original:
        raise ValueError('selected_operation_id exceeds original_operation_count')
    if summary_only and original is not None and original > 1 and selected is None:
        raise ValueError('selected_operation_id required for a summary-only selected view')
    return selected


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
                operation_id = _selected_id(row, summary_only=True) or 1
                patient_windows.append(_window(row, operation_id, 'legacy_summary'))
    else:
        with operations_path.open(encoding='utf-8-sig', newline='') as stream:
            reader = csv.DictReader(stream)
            headers = reader.fieldnames or []
            if not REQUIRED_COLUMNS.issubset(headers) or len(headers) != len(set(headers)):
                raise ValueError('operations.csv requires unique patient, operation and boundary columns')
            for row in reader:
                if None in row or any(value is None for value in row.values()):
                    raise ValueError('Invalid record shape in operations.csv')
                pid = row['patient_id'].strip()
                if not pid:
                    raise ValueError('Missing patient_id in operations.csv')
                if pid not in result:
                    continue
                result[pid].append(_window(row, _integer(row['operation_id'], 'operation_id')))
        for pid, windows in result.items():
            if pid in counts and counts[pid] != len(windows):
                raise ValueError('summary.csv operation_count does not match operations.csv rows')
    for pid, windows in result.items():
        selected = _selected_id(summary.get(pid, {}))
        if selected is not None and windows and (
            len(windows) != 1 or windows[0].operation_id != selected
        ):
            raise ValueError('selected_operation_id does not match operations.csv')
        windows.sort(key=lambda window: window.operation_id)
        for index, window in enumerate(windows):
            if index and window.operation_id == windows[index - 1].operation_id:
                raise ValueError('Duplicate operation_id in operations.csv')
            _validate_window(window)
            if index == len(windows) - 1:
                if window.transition_status == 'next_operation_start':
                    original_count = summary.get(pid, {}).get('original_operation_count')
                    if (original_count is None
                            or window.operation_id >= _integer(
                                original_count, 'original_operation_count', allow_zero=True)):
                        raise ValueError('next_operation_start requires a later original operation')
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
            if window.postoperative_transition is not None and window.postoperative_transition > next_start:
                raise ValueError('Postoperative transition must not exceed next operation start')
            if window.postoperative_end is None:
                window = replace(window, postoperative_end=next_start,
                                 transition_status='next_operation_start')
                windows[index] = window
            lower = window.postoperative_transition
            if window.transition_status == 'next_operation_start':
                if window.postoperative_end != next_start:
                    raise ValueError('Fallback cap must equal the next operation start')
                lower = next_start
            following = windows[index + 1]
            if lower is not None:
                if following.preoperative_start is None:
                    windows[index + 1] = replace(following, preoperative_start=lower)
                elif following.preoperative_start != lower:
                    raise ValueError('Preoperative start must match the preceding transition')
            elif (following.preoperative_start is not None and window.postoperative_end is not None
                    and following.preoperative_start < window.postoperative_end):
                raise ValueError('Preoperative start overlaps the preceding postoperative period')
    return {pid: tuple(windows) for pid, windows in result.items()}
