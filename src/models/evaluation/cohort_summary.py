"""Aggregate-only descriptive summaries for labeled patient matrices."""

import re
from collections import Counter
from math import isfinite
from statistics import mean, median, stdev

from src.models.contracts import (
    TARGET_DISPLAY_NAMES,
    TARGETS,
    is_binary_target,
    is_forbidden_predictor,
)
from src.models.data import UNKNOWN
from src.utils.privacy import MINIMUM_PUBLIC_COUNT

MIN_CATEGORY_COUNT = MINIMUM_PUBLIC_COUNT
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



def _is_sensitive_name(name):
    """Identify names that may expose personal identifiers or dates."""
    separated = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1_\2", name)
    separated = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", separated)
    normalized = re.sub(r"[^a-z0-9]+", "_", separated.casefold()).strip("_")
    tokens = set(normalized.split("_"))
    compounds = {"medical_record_number", "record_number", "patient_number"}
    return bool(tokens & SENSITIVE_NAME_TOKENS) or any(
        compound in normalized for compound in compounds
    )


def _is_missing(value):
    """Return whether a value matches the project's missing-value markers."""
    if value is None:
        return True
    normalized = str(value).strip().casefold()
    return normalized in UNKNOWN


def _number(value):
    """Convert a value to a finite float, or return None when invalid."""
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


def _numeric_summary(values):
    """Summarize numeric observations while suppressing small-cell statistics."""
    result = {
        "kind": "numeric",
        "observed_count": None,
        "missing_count": None,
        "missing_percent": None,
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
    """Summarize feature missingness and numeric or categorical observations."""
    values = [row.get(feature) for row in rows]
    observed = [value for value in values if not _is_missing(value)]
    numeric_values = [_number(value) for value in observed]
    if observed and all(value is not None for value in numeric_values):
        return _numeric_summary(numeric_values)

    counts = Counter(str(value).strip() for value in observed)
    categories = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
    suppressed = (
        any(count < MIN_CATEGORY_COUNT for _, count in categories)
        or len(categories) > MAX_CATEGORIES
    )
    return {
        "kind": "categorical",
        "observed_count": None,
        "missing_count": None,
        "missing_percent": None,
        "categories": (
            [
                {
                    "category": category,
                    "count": None,
                    "percent": None,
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
    """Group rows by target label and summarize non-sensitive features."""
    target_groups = []
    values_by_label = {label: [] for label in TARGETS[target]}
    for row in rows:
        value = row.get(target)
        if _is_missing(value):
            continue
        raw = str(value).strip()
        if is_binary_target(target) and raw == "+1":
            raw = "1"
        if raw not in {str(label) for label in TARGETS[target]}:
            raise ValueError(f"Invalid {target} value in cohort matrix")
        values_by_label[int(raw)].append(row)
    for label, name in zip(TARGETS[target], TARGET_DISPLAY_NAMES[target]):
        group_rows = values_by_label[label]
        if len(group_rows) < MIN_CATEGORY_COUNT:
            continue
        target_groups.append(
            {
                "label": label,
                "name": name,
                "patients": None,
                "features": {
                    feature: _feature_summary(group_rows, feature)
                    for feature in features
                    if not _is_sensitive_name(feature)
                },
            }
        )
    return {
        "known_label_patients": None,
        "unknown_label_patients": None,
        "groups": target_groups,
    }


def summarize_cohort(rows, features):
    """Summarize matrix rows without emitting patient-level records or IDs.

    Summaries cover all rows supplied from the original matrix, before any
    optional evidence-cohort filter or model split is applied. Categorical
    Target groups below five observations and categorical cells below five are
    omitted. Exact target totals, group sizes, and feature counts/percentages are
    withheld to prevent complementary-count recovery. Identifier-like features
    are omitted entirely; high-cardinality fields are suppressed.
    """
    rows = list(rows)
    features = list(features)
    if len(set(features)) != len(features) or any(not isinstance(key, str) or not key for key in features):
        raise ValueError("Features must be distinct nonempty names")
    if any(is_forbidden_predictor(feature) for feature in features):
        raise ValueError("Outcome and postoperative columns cannot be predictors")
    return {
        "schema_version": 2,
        "scope": "all_matrix_rows_before_evidence_filter_and_model_split",
        "privacy": {
            "aggregate_only": True,
            "identifiers_included": False,
            "identifier_like_features_excluded": True,
            "exact_counts_included": False,
            "minimum_category_count": MIN_CATEGORY_COUNT,
            "maximum_categories": MAX_CATEGORIES,
        },
        **{target: _target_summary(rows, target, features) for target in TARGETS},
    }
