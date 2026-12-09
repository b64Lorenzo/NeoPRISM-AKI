"""Target semantics and predictor safety without clinical assessment or backends."""

TARGETS = {
    "aki_label": (-1, 1),
    "mortality_label": (-1, 1),
    "favourable_label": (-1, 1),
    "aki_stage": (0, 1, 2, 3),
    "aki_observed_stage": (0, 1, 2, 3),
}
BINARY_TARGETS = frozenset(target for target, labels in TARGETS.items() if labels == (-1, 1))
TARGET_DISPLAY_NAMES = {
    "aki_label": ("No AKI", "AKI"),
    "mortality_label": ("No mortality", "Mortality"),
    "favourable_label": ("Unfavourable", "Favourable"),
    "aki_stage": ("Stage 0", "Stage 1", "Stage 2", "Stage 3"),
    "aki_observed_stage": (
        "Provisional observed stage 0", "Provisional observed stage 1",
        "Provisional observed stage 2", "Provisional observed stage 3",
    ),
}
OUTCOME_COLUMNS = frozenset(
    {"patient_id", "B_i", "D_i", "G_i", "binary_label", "stage", *TARGETS}
)
RESEARCH_AUDIT_COLUMNS = (
    "assessment", "assessment_provenance", "baseline_scope", "baseline_lookback_hours",
    "operation_start_minutes", "operation_end_minutes", "postoperative_end_minutes",
    "preoperative_start_minutes", "postoperative_transition_minutes", "transition_status",
    "admission_start_minutes", "admission_end_minutes", "admission_status",
    "baseline_strategy", "baseline_admission_boundary_status",
    "baseline_eligible_preoperation_reading_count",
    "baseline_eligible_previous_postoperative_reading_count",
    "baseline_eligibility_reason", "baseline_coincident_conflict", "baseline_mg_dl",
    "baseline_reference_mg_dl", "baseline_reference_original_value",
    "baseline_reference_unit", "baseline_reference_timestamp_minutes",
    "baseline_reference_phase", "baseline_reference_operation_id",
    "baseline_reference_source_field", "baseline_reference_value_origin",
    "highest_trigger_reference_mg_dl", "highest_trigger_reference_timestamp_minutes",
    "highest_trigger_reference_phase", "highest_trigger_reference_operation_id",
    "highest_trigger_observation_timestamp_minutes", "creatinine_pre_post_eligible",
    "creatinine_pre_post_eligibility_reason", "selected_operation_id",
    "selected_for_analysis", "selection_policy", "selected_outcome_availability",
    "selected_aki_observed_stage", "aki_observed_stage_status", "aki_observed_stage_reason",
    "all_operation_highest_observed_stage",
    "automatic_aki_observed_stage", "reference_timestamp_minutes",
    "reference_operation_id", "eligibility_reason",
)
METADATA_COLUMNS = frozenset(
    {
        "label_status", "label_reason", "aki_status", "aki_reason",
        "mortality_status", "mortality_reason", "favourable_status", "favourable_reason",
        "recorded_deceased", "aki_evidence", "mortality_evidence", "favourable_evidence",
        "operation_id", "highest_observed_stage", "operation_count", "assessed_operations",
        "postoperative_mode", "death_time_minutes", "verified_death_minutes",
        "renal_followup_end_minutes", "survival_verified_through_minutes", "termination",
        "provenance", "outcome_evidence_provenance", "label_source", "mortality_window_hours",
        "evidence", "renal_negative_adequate", "renal_maximum_ascertained",
        "status", "reason",
        "assessment", "assessment_provenance",
        "baseline_scope", "baseline_lookback_hours", "baseline_strategy",
        "baseline_admission_boundary_status", "baseline_eligible_preoperation_reading_count",
        "baseline_eligible_previous_postoperative_reading_count", "baseline_eligibility_reason",
        "baseline_coincident_conflict", "baseline_mg_dl", "baseline_reference_mg_dl",
        "baseline_reference_original_value", "baseline_reference_unit",
        "baseline_reference_timestamp_minutes", "baseline_reference_phase",
        "baseline_reference_operation_id", "baseline_reference_source_field",
        "baseline_reference_value_origin", "highest_trigger_reference_mg_dl",
        "highest_trigger_reference_timestamp_minutes", "highest_trigger_reference_phase",
        "highest_trigger_reference_operation_id", "highest_trigger_observation_timestamp_minutes",
        "creatinine_pre_post_eligible", "creatinine_pre_post_eligibility_reason",
        "selected_operation_id", "selected_for_analysis", "selection_policy",
        "selected_outcome_availability", "all_operation_highest_observed_stage",
        "reference_timestamp_minutes", "reference_operation_id", "eligibility_reason",
        *(f"{target}_{suffix}" for target in TARGETS for suffix in ("status", "reason")),
        *(f"{target}_{suffix}" for target in ("B_i", "D_i", "G_i") for suffix in ("status", "reason")),
    }
) | frozenset(RESEARCH_AUDIT_COLUMNS)
_OUTCOME_METADATA_COLUMNS = OUTCOME_COLUMNS | METADATA_COLUMNS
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


def is_outcome_metadata_column(column):
    """Identify outcome and assessment metadata, with or without a phase prefix."""
    if not isinstance(column, str):
        return False
    name = column.rsplit("/", 1)[-1]
    return column in _OUTCOME_METADATA_COLUMNS or name in _OUTCOME_METADATA_COLUMNS


def is_forbidden_predictor(column):
    """Identify exported outcomes, assessment metadata and postoperative predictors."""
    return is_outcome_metadata_column(column) or is_postoperative_predictor(column)


def is_postoperative_predictor(column):
    """Identify phase-qualified postoperative columns, which must be rejected."""
    return isinstance(column, str) and column.startswith("postoperative/")
