"""Extensible, deterministic, patient-local derivations.

Register new functions with @register("method_name"). Each function accepts a
DerivationContext and configured Parameter, and returns a DerivedValue or None.
No statistical fitting or cross-patient information is performed here.
"""
from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.preprocessing.parameters.config import ExtractionConfig, Parameter

WEIGHT_TO_KG = {"kg": 1.0, "g": 0.001, "lb": 0.45359237}
HEIGHT_TO_M = {"m": 1.0, "cm": 0.01, "in": 0.0254}
DURATION_TO_MINUTES = {"minutes": 1, "min": 1, "hours": 60, "h": 60, "days": 1440, "d": 1440}

@dataclass(frozen=True)
class DerivedValue:
    """One derived numeric observation with provenance and optional relative time."""

    value: float
    source_field: str
    origin: str
    time_minutes: str = ""

@dataclass
class DerivationContext:
    """Hold selected patient observations and explicit timeline bounds for derivation."""

    rows: dict[str, list[dict[str, str]]]
    boundaries: dict[str, float | None]

    def last_preoperative(self, identifier: str) -> float | None:
        """Select the last local preoperative reading or a unique static value."""
        timed: list[tuple[float, float]] = []
        untimed: set[float] = set()
        lower = self.boundaries.get("preoperative_start_minutes")
        upper = self.boundaries.get("operation_start_minutes", 0.0)
        for row in self.rows["preoperative"]:
            if row["parameter_id"] != identifier:
                continue
            try:
                value = float(row["value"])
                if not math.isfinite(value) or value <= 0:
                    continue
                stamp = row.get("time_minutes", "")
                if stamp:
                    time = float(stamp)
                    if (math.isfinite(time) and upper is not None and time < upper
                            and (lower is None or time >= lower)):
                        timed.append((time, value))
                else:
                    untimed.add(value)
            except (TypeError, ValueError):
                continue
        if timed:
            return max(timed, key=lambda pair: pair[0])[1]
        return next(iter(untimed)) if len(untimed) == 1 else None

Derivation = Callable[[DerivationContext, "Parameter"], DerivedValue | None]
Validator = Callable[["Parameter", Mapping[str, "Parameter"]], None]
_REGISTRY: dict[str, Derivation] = {}
_VALIDATORS: dict[str, Validator] = {}

def register(name: str, *, validator: Validator | None = None):
    """Register a computation and optional catalog validator without ID defaults."""
    def decorator(func: Derivation) -> Derivation:
        """Register the function under its name and return it for decorator use."""
        if not name or name in _REGISTRY:
            raise ValueError(f"Duplicate or empty derivation name: {name!r}")
        _REGISTRY[name] = func
        if validator is not None:
            _VALIDATORS[name] = validator
        return func
    return decorator

def get_derivation(name: str) -> Derivation:
    """Resolve an explicitly selected computation or reject an unknown method."""
    try:
        return _REGISTRY[name]
    except KeyError as exc:
        raise ValueError(f"Unknown derivation {name!r}; available: {sorted(_REGISTRY)}") from exc

def validate_derivation(parameter: Parameter, catalog: Mapping[str, Parameter]) -> None:
    """Validate method-specific configuration before any source data is opened."""
    if parameter.derive == "none":
        return
    get_derivation(parameter.derive)
    validator = _VALIDATORS.get(parameter.derive)
    if validator is not None:
        validator(parameter, catalog)


def _bmi_options(parameter: Parameter) -> dict[str, str]:
    """Require explicitly configured BMI roles and compatible input/output units."""
    options = dict(parameter.derive_options)
    required = ("weight_parameter_id", "height_parameter_id", "weight_unit", "height_unit")
    missing = [key for key in required if not options.get(key, "").strip()]
    if not parameter.unit.strip():
        missing.append("unit")
    if missing:
        raise ValueError(f"{parameter.id}: BMI requires explicit options: {', '.join(missing)}")
    if options["weight_parameter_id"] == options["height_parameter_id"]:
        raise ValueError(f"{parameter.id}: BMI requires distinct input parameter IDs")
    if options["weight_unit"].casefold() not in WEIGHT_TO_KG or options["height_unit"].casefold() not in HEIGHT_TO_M:
        raise ValueError(f"{parameter.id}: unsupported BMI input units")
    if parameter.unit.casefold() not in {"kg/m^2", "kg/m2", "kg/m²"}:
        raise ValueError(f"{parameter.id}: unsupported BMI output unit")
    return options


def _validate_bmi(parameter: Parameter, catalog: Mapping[str, Parameter]) -> None:
    """Check BMI dependency references and scope without assuming catalog names."""
    options = _bmi_options(parameter)
    if parameter.type != "numeric" or parameter.timed or parameter.phases != ("preoperative",):
        raise ValueError(f"{parameter.id}: BMI must be numeric, untimed, preoperative")
    for identifier_key, unit_key in (
        ("weight_parameter_id", "weight_unit"),
        ("height_parameter_id", "height_unit"),
    ):
        identifier = options[identifier_key]
        if identifier == parameter.id:
            raise ValueError(f"{parameter.id}: BMI cannot depend on itself")
        if identifier not in catalog:
            raise ValueError(f"{parameter.id}: missing configured dependency {identifier!r}")
        source = catalog[identifier]
        if source.type != "numeric" or source.phases != ("preoperative",):
            raise ValueError(f"{parameter.id}: dependency {identifier!r} must be preoperative numeric")
        source_unit = source.unit.strip().casefold()
        if source_unit and source_unit != options[unit_key].casefold():
            raise ValueError(f"{parameter.id}: BMI input unit conflicts with dependency {identifier!r}")


@register("bmi", validator=_validate_bmi)
def bmi(context: DerivationContext, parameter: Parameter) -> DerivedValue | None:
    """Compute BMI from declared inputs, returning missing for unusable values."""
    options = _bmi_options(parameter)
    weight_id = options["weight_parameter_id"]
    height_id = options["height_parameter_id"]
    weight = context.last_preoperative(weight_id)
    height = context.last_preoperative(height_id)
    if weight is None or height is None:
        return None
    try:
        kg = weight * WEIGHT_TO_KG[options["weight_unit"].casefold()]
        meters = height * HEIGHT_TO_M[options["height_unit"].casefold()]
    except KeyError as exc:
        raise ValueError(f"Unsupported BMI unit for {parameter.id}") from exc
    value = kg / (meters * meters) if meters > 0 else float("nan")
    if not math.isfinite(value) or value <= 0:
        return None
    return DerivedValue(value, f"derived:{weight_id}+{height_id}",
                        "derived_bmi_from_weight_height")

def _validate_duration(parameter: Parameter, catalog: Mapping[str, Parameter]) -> None:
    """Require the declared duration rule to have scope and a supported output unit."""
    if parameter.phases != ("intraoperative",) or parameter.type != "numeric" or parameter.timed:
        raise ValueError(f"{parameter.id}: operation_duration requires intraoperative, numeric, timed=false")
    if parameter.unit.strip().casefold() not in DURATION_TO_MINUTES:
        raise ValueError(f"{parameter.id}: operation_duration requires an explicit supported unit")


@register("operation_duration", validator=_validate_duration)
def operation_duration(context: DerivationContext, parameter: Parameter) -> DerivedValue | None:
    """Convert selected operation-union duration to its unit, or return None if invalid."""
    if "operation_duration_minutes" in context.boundaries:
        total_minutes = context.boundaries["operation_duration_minutes"]
        if total_minutes is None or not math.isfinite(total_minutes) or total_minutes <= 0:
            return None
    else:
        start = context.boundaries.get("operation_start")
        end = context.boundaries.get("operation_end")
        if start is None or end is None or not math.isfinite(start) or not math.isfinite(end) or end <= start:
            return None
        total_minutes = (end - start) / 60.0

    unit = parameter.unit.strip().casefold()
    return DerivedValue(total_minutes / DURATION_TO_MINUTES[unit], "derived:operation_start+operation_end",
                        "derived_operation_duration")

def derive_patient_parameters(extracted: dict[str, list[dict[str, str]]],
                              config: ExtractionConfig,
                              boundaries: dict[str, float | None] | None = None) -> None:
    """Apply configured derivations, preserving observed values and provenance.

    Iterates to support chained derivations; an unresolved rule stays missing.
    Cycles cannot produce values unless they have independent observed inputs.
    """
    context = DerivationContext(extracted, boundaries or {})
    pending = [p for p in config.parameters if p.derive != "none"]
    for _ in range(len(pending)):
        progressed = False
        remaining = []
        for parameter in pending:
            phase = parameter.phases[0]
            if any(row["parameter_id"] == parameter.id for row in extracted[phase]):
                continue
            result = get_derivation(parameter.derive)(context, parameter)
            if result is None:
                remaining.append(parameter)
                continue
            if not math.isfinite(result.value):
                raise ValueError(f"Nonfinite derived result for {parameter.id}")
            extracted[phase].append({
                "time_minutes": result.time_minutes,
                "parameter_id": parameter.id,
                "value": format(result.value, ".12g"),
                "unit": parameter.unit,
                "type": parameter.type,
                "source_field": result.source_field,
                "value_origin": result.origin,
                "operation_id": str(context.boundaries.get("selected_operation_id") or ""),
            })
            progressed = True
        pending = remaining
        if not progressed:
            break
