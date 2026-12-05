"""Pure admission validation and operation-relative phase intervals."""

from bisect import bisect_left
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from math import isfinite
from numbers import Real
from typing import Literal

from src.utils.logger import log_failure


@dataclass(frozen=True)
class Operation:
    """One episode with an effective cap and separately evidenced transition.

    ``explicit`` identifies a configured postoperative marker; otherwise the
    cap comes from ``next_operation_start`` or ``admission_end``. ``unverified``
    means no transition is established, not verified infinite follow-up.
    The first preoperative lower bound is intentionally unknown/unbounded.
    """

    operation_id: int
    start: float
    end: float | None
    postoperative_end: float | None
    preoperative_start: float | None = None
    postoperative_transition: float | None = None
    transition_status: str = "unverified"


@dataclass(frozen=True)
class Timeline:
    """Immutable patient-wide boundaries and phase lookup, in normalized seconds."""

    operations: tuple[Operation, ...]
    admission_start: float | None
    admission_end: float | None
    admission_status: Literal["verified", "unverified"]
    time_origin: float | None
    time_origin_kind: Literal["first_operation", "first_observation", "unavailable"]

    @property
    def operation_count(self) -> int:
        """Count detected starts, including an incomplete final episode."""
        return len(self.operations)

    def phase_at(self, t: float) -> tuple[str, int | None] | None:
        """Locate a half-open local phase without merging interoperative care."""
        t = _finite_time(t)
        if self.operations and t < self.operations[0].start:
            return "preoperative", None
        for operation in self.operations:
            if t < operation.start:
                if operation.preoperative_start is not None and t >= operation.preoperative_start:
                    return "preoperative", operation.operation_id
                return None
            if operation.end is None:
                return None
            if t < operation.end:
                return "intraoperative", operation.operation_id
            if operation.postoperative_end is None or t < operation.postoperative_end:
                return "postoperative", operation.operation_id
        return None


def _finite_time(value: float) -> float:
    """Normalize a real timestamp, rejecting booleans and nonfinite values."""
    message = "Timeline timestamps must be finite numbers"
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(message)  # noqa: TRY004 - normalization uses ValueError
    try:
        result = float(value)
    except (OverflowError, TypeError, ValueError):
        raise ValueError(message) from None
    if not isfinite(result):
        raise ValueError(message)
    return result


def _times(values: Iterable[float]) -> set[float]:
    """Deduplicate an iterable of normalized markers without parsing strings."""
    message = "Timeline markers must be iterables of finite numbers"
    if isinstance(values, (str, bytes, bytearray)):
        raise ValueError(message)  # noqa: TRY004 - normalization uses ValueError
    try:
        return {_finite_time(t) for t in values}
    except TypeError:
        raise ValueError(message) from None


def _all_times(
    documents: Sequence[Mapping[str, Iterable[float]]], key: str
) -> set[float]:
    """Collect one marker role after per-document admission validation."""
    return {t for document in documents for t in _times(document.get(key, ()))}


def build_timeline(
    events_by_document: Sequence[Mapping[str, Iterable[float]]],
    *,
    admission_consistency: str = "if_present",
    first_observation: float | None = None,
) -> Timeline:
    """Validate admission evidence before globally merging operation markers.

    Inputs must already be finite seconds; source strings are never decoded here.
    Missing admission evidence is unverified unless strict mode rejects it.
    """
    if admission_consistency not in ("if_present", "strict"):
        raise ValueError("Unknown admission consistency mode")
    if first_observation is not None:
        first_observation = _finite_time(first_observation)
    admission_values: dict[str, set[float]] = {
        "admission_start": set(),
        "admission_end": set(),
    }
    verified = bool(events_by_document)
    for document_index, document in enumerate(events_by_document, start=1):
        for key, known in admission_values.items():
            values = _times(document.get(key, ()))
            if len(values) > 1:
                log_failure(
                    "timeline",
                    "admission_marker_conflict",
                    role=key,
                    scope="within_document",
                    document_index=document_index,
                    distinct_timestamp_count=len(values),
                )
                raise ValueError(
                    f"Conflicting {key} markers within a source document"
                )
            if values and known and values != known:
                log_failure(
                    "timeline",
                    "admission_marker_conflict",
                    role=key,
                    scope="across_documents",
                    document_index=document_index,
                    distinct_timestamp_count=len(values),
                    previously_known_count=len(known),
                )
                raise ValueError(
                    f"Conflicting {key} markers across source documents"
                )
            if not values:
                verified = False
                if admission_consistency == "strict":
                    raise ValueError(
                        "Both admission markers are required in every document"
                    )
            known.update(values)
    admission_start = next(iter(admission_values["admission_start"]), None)
    admission_end = next(iter(admission_values["admission_end"]), None)
    if (
        admission_start is not None
        and admission_end is not None
        and admission_start >= admission_end
    ):
        raise ValueError("Admission start must precede admission end")
    status: Literal["verified", "unverified"] = "verified" if verified else "unverified"
    starts = _all_times(events_by_document, "operation_start")
    ends = _all_times(events_by_document, "operation_end")
    post_ends = _all_times(events_by_document, "postoperative_end")
    if starts & ends:
        raise ValueError("Operation start/end markers collide")
    if ends and (not starts or min(ends) < min(starts)):
        raise ValueError("Operation end has no preceding start")
    if not starts:
        if post_ends:
            raise ValueError("Postoperative end has no completed operation")
        origin_kind: Literal["first_observation", "unavailable"] = (
            "first_observation" if first_observation is not None else "unavailable"
        )
        return Timeline(
            (), admission_start, admission_end, status, first_observation, origin_kind
        )
    boundaries: list[tuple[float, float | None]] = []
    open_start = None
    for t in sorted(starts | ends):
        if t in starts and open_start is None:
            open_start = t
        elif t in ends and open_start is not None:
            boundaries.append((open_start, t))
            open_start = None
    if open_start is not None:
        boundaries.append((open_start, None))
    actual_starts = [start for start, _ in boundaries]
    post_caps: dict[int, float] = {}
    for t in post_ends:
        # A marker exactly at the next start can close the preceding post period.
        index = bisect_left(actual_starts, t) - 1
        end = boundaries[index][1] if index >= 0 else None
        if end is None or t < end:
            raise ValueError("Postoperative end has no preceding completed operation")
        post_caps[index] = min(t, post_caps.get(index, t))
    operations: list[Operation] = []
    for i, (start, end) in enumerate(boundaries):
        if admission_start is not None and start < admission_start:
            raise ValueError("Operation starts before admission")
        if admission_end is not None and (
            start >= admission_end or (end is not None and end > admission_end)
        ):
            raise ValueError("Operation is outside admission end")
        next_start = boundaries[i + 1][0] if i + 1 < len(boundaries) else None
        caps = [
            t for t in (next_start, admission_end, post_caps.get(i)) if t is not None
        ]
        cap = min(caps) if caps and end is not None else None
        transition = post_caps.get(i)
        if transition is not None:
            transition_status = "explicit"
        elif cap is not None:
            transition_status = "next_operation_start" if cap == next_start else "admission_end"
        else:
            transition_status = "unverified"
        operations.append(Operation(
            i + 1, start, end, cap,
            operations[-1].postoperative_end if operations else None,
            transition, transition_status,
        ))
    return Timeline(
        tuple(operations),
        admission_start,
        admission_end,
        status,
        operations[0].start,
        "first_operation",
    )
