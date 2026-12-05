"""Target semantics and predictor safety without clinical assessment or backends."""

TARGETS = {
    "aki_label": (-1, 1),
    "mortality_label": (-1, 1),
    "favourable_label": (-1, 1),
    "aki_stage": (0, 1, 2, 3),
}
BINARY_TARGETS = frozenset(target for target, labels in TARGETS.items() if labels == (-1, 1))
TARGET_DISPLAY_NAMES = {
    "aki_label": ("No AKI", "AKI"),
    "mortality_label": ("No mortality", "Mortality"),
    "favourable_label": ("Unfavourable", "Favourable"),
    "aki_stage": ("Stage 0", "Stage 1", "Stage 2", "Stage 3"),
}
OUTCOME_COLUMNS = frozenset(
    {"patient_id", "B_i", "D_i", "G_i", "binary_label", "stage", *TARGETS}
)
METADATA_COLUMNS = frozenset(
    {
        "label_status", "label_reason", "aki_status", "aki_reason",
        "mortality_status", "mortality_reason", "favourable_status", "favourable_reason",
        "aki_evidence", "mortality_evidence", "favourable_evidence",
        "operation_id", "highest_observed_stage", "operation_count", "assessed_operations",
        "postoperative_mode", "death_time_minutes", "verified_death_minutes",
        "renal_followup_end_minutes", "survival_verified_through_minutes", "termination",
        "provenance", "outcome_evidence_provenance", "label_source", "mortality_window_hours",
        "evidence", "renal_negative_adequate", "renal_maximum_ascertained",
        "status", "reason",
        *(f"{target}_{suffix}" for target in TARGETS for suffix in ("status", "reason")),
        *(f"{target}_{suffix}" for target in ("B_i", "D_i", "G_i") for suffix in ("status", "reason")),
    }
)
HIDDEN_ACTIVATIONS = ("relu", "leaky_relu", "sigmoid", "tanh", "linear")


def is_binary_target(target):
    """Return whether the selected target uses the shared signed binary contract."""
    return target in BINARY_TARGETS


def target_semantics(target) -> dict[str, object]:
    """Describe saved class meanings without deriving or reclassifying outcomes."""
    if target not in TARGETS:
        raise ValueError("Unsupported model target")
    semantics: dict[str, object] = {
        "labels": dict(zip(map(str, TARGETS[target]), TARGET_DISPLAY_NAMES[target]))
    }
    if is_binary_target(target):
        semantics.update(positive_label=1, positive_is_adverse=target != "favourable_label")
    return semantics


def artifact_target(payload, *, legacy_binary=False):
    """Validate saved target meanings, treating targetless legacy binaries as AKI."""
    if not isinstance(payload, dict):
        raise TypeError("Malformed model artifact target")
    target = payload.get("target_column", "aki_label" if legacy_binary else None)
    if not isinstance(target, str) or target not in TARGETS:
        raise ValueError("Unsupported model target")
    if legacy_binary and not is_binary_target(target):
        raise ValueError("Binary artifact requires a signed binary target")
    expected = target_semantics(target)
    if "target_semantics" in payload:
        semantics = payload["target_semantics"]
        if not isinstance(semantics, dict) or semantics != expected:
            raise ValueError("Artifact target semantics do not match selected target")
        if is_binary_target(target) and (
            type(semantics["positive_label"]) is not int
            or type(semantics["positive_is_adverse"]) is not bool
        ):
            raise ValueError("Malformed binary target semantics")
    if "labels" in payload and payload["labels"] != expected["labels"]:
        raise ValueError("Artifact label semantics do not match selected target")
    return target


def is_forbidden_predictor(column):
    """Identify exported outcomes, assessment metadata and postoperative predictors."""
    return (
        column in OUTCOME_COLUMNS
        or column in METADATA_COLUMNS
        or column.startswith("postoperative/")
    )
