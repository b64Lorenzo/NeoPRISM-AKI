"""Aggregate-only descriptive summaries for labeled patient matrices."""

import re
from collections import Counter
from math import isfinite
from statistics import mean, median, stdev

from src.models.data import UNKNOWN

MIN_CATEGORY_COUNT = 5
MAX_CATEGORIES = 20
SENSITIVE_NAME_TOKENS = {
    "address",
    "birthdate",
    "date",
    "datetime",
    "dob",
    "email",
    "id",
    "identifier",
    "medical_record_number",
    "mrn",
    "name",
    "phone",
    "record_number",
    "ssn",
    "timestamp",
}
TARGETS = {
    "aki_label": ((-1, "No AKI"), (1, "AKI")),
    "aki_stage": ((0, "Stage 0"), (1, "Stage 1"), (2, "Stage 2"), (3, "Stage 3")),
}


def _is_sensitive_name(name):
    separated = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1_\2", name)
    separated = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", separated)
    normalized = re.sub(r"[^a-z0-9]+", "_", separated.casefold()).strip("_")
    tokens = set(normalized.split("_"))
    compounds = {"medical_record_number", "record_number", "patient_number"}
    return bool(tokens & SENSITIVE_NAME_TOKENS) or any(
        compound in normalized for compound in compounds
    )


def _is_missing(value):
    return value is None or str(value).strip().casefold() in UNKNOWN


def _number(value):
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if isfinite(result) else None


def _quartile(values, fraction):
    """Linear interpolation at the requested fraction of sorted values."""
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def _numeric_summary(values, missing_count, total):
    result = {
        "kind": "numeric",
        "observed_count": len(values),
        "missing_count": missing_count,
        "missing_percent": round(100 * missing_count / total, 2) if total else 0.0,
    }
    statistic_fields = ("mean", "median", "sd", "minimum", "q1", "q3", "iqr", "maximum")
    if len(values) < MIN_CATEGORY_COUNT:
        result.update(
            {
                "statistics_suppressed": True,
                "statistics_suppression_reason": "small_cell",
                **{field: None for field in statistic_fields},
            }
        )
        return result
    q1 = _quartile(values, 0.25)
    q3 = _quartile(values, 0.75)
    result.update(
        {
            "statistics_suppressed": False,
            "statistics_suppression_reason": None,
            "mean": mean(values),
            "median": median(values),
            "sd": stdev(values) if len(values) > 1 else None,
            "minimum": min(values),
            "q1": q1,
            "q3": q3,
            "iqr": q3 - q1,
            "maximum": max(values),
        }
    )
    return result


def _feature_summary(rows, feature):
    values = [row.get(feature) for row in rows]
    observed = [value for value in values if not _is_missing(value)]
    missing_count = len(values) - len(observed)
    numeric_values = [_number(value) for value in observed]
    if observed and all(value is not None for value in numeric_values):
        return _numeric_summary(numeric_values, missing_count, len(rows))

    counts = Counter(str(value).strip() for value in observed)
    categories = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
    suppressed = (
        any(count < MIN_CATEGORY_COUNT for _, count in categories)
        or len(categories) > MAX_CATEGORIES
    )
    return {
        "kind": "categorical",
        "observed_count": len(observed),
        "missing_count": missing_count,
        "missing_percent": round(100 * missing_count / len(rows), 2) if rows else 0.0,
        "categories": (
            [
                {
                    "category": category,
                    "count": count,
                    "percent": round(100 * count / len(observed), 2),
                }
                for category, count in categories
            ]
            if not suppressed
            else []
        ),
        "categories_suppressed": suppressed,
        "category_suppression_reason": (
            "small_cell" if suppressed and len(categories) <= MAX_CATEGORIES else
            "too_many_categories" if suppressed else None
        ),
    }


def _target_summary(rows, target, features):
    target_groups = []
    values_by_label = {label: [] for label, _ in TARGETS[target]}
    for row in rows:
        raw = str(row.get(target, "") or "").strip()
        if raw.casefold() in UNKNOWN:
            continue
        if target == "aki_label" and raw == "+1":
            raw = "1"
        if raw not in {str(label) for label, _ in TARGETS[target]}:
            raise ValueError(f"Invalid {target} value in cohort matrix")
        values_by_label[int(raw)].append(row)
    known_count = sum(len(group_rows) for group_rows in values_by_label.values())
    for label, name in TARGETS[target]:
        group_rows = values_by_label[label]
        if not group_rows:
            continue
        target_groups.append(
            {
                "label": label,
                "name": name,
                "patients": len(group_rows),
                "features": {
                    feature: _feature_summary(group_rows, feature)
                    for feature in features
                    if not _is_sensitive_name(feature)
                },
            }
        )
    return {
        "known_label_patients": known_count,
        "unknown_label_patients": len(rows) - known_count,
        "groups": target_groups,
    }


def summarize_cohort(rows, features):
    """Summarize matrix rows without emitting patient-level records or IDs.

    Summaries cover all rows supplied from the original matrix, before any
    optional evidence-cohort filter or model split is applied. Categorical
    cells below five observations and fields with over twenty categories are
    suppressed. Identifier-like feature names are omitted entirely.
    """
    rows = list(rows)
    features = list(features)
    if len(set(features)) != len(features) or any(not isinstance(key, str) or not key for key in features):
        raise ValueError("Features must be distinct nonempty names")
    return {
        "schema_version": 1,
        "scope": "all_matrix_rows_before_evidence_filter_and_model_split",
        "privacy": {
            "aggregate_only": True,
            "identifiers_included": False,
            "identifier_like_features_excluded": True,
            "minimum_category_count": MIN_CATEGORY_COUNT,
            "maximum_categories": MAX_CATEGORIES,
        },
        "aki_label": _target_summary(rows, "aki_label", features),
        "aki_stage": _target_summary(rows, "aki_stage", features),
    }
