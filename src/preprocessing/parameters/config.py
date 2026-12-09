"""INI configuration for phase-aware parameter extraction."""

from __future__ import annotations

import configparser
from dataclasses import dataclass
from pathlib import Path

from src.utils.patient_files import DEFAULT_GROUPING, GROUPING_POLICIES

PHASES = (
    "preoperative",
    "intraoperative",
    "postoperative",
)

EXTRACTION_SCOPES = (*PHASES, "unphased")

TYPES = {
    "numeric",
    "str",
    "bool",
    "timeseries",
}


def _items(value: str) -> tuple[str, ...]:
    """Split configured comma-separated INI values into nonempty items in source order."""
    return tuple(item.strip() for item in value.split(",") if item.strip())


@dataclass(frozen=True)
class Parameter:
    """One typed source or derived parameter, its phases and method-owned options."""

    id: str
    phases: tuple[str, ...]
    source_fields: tuple[str, ...]
    type: str
    unit: str
    timed: bool
    derive: str = "none"
    derive_options: tuple[tuple[str, str], ...] = ()

    @property
    def phase(self) -> str:
        """Compatibility display for code expecting .phase."""
        return ", ".join(self.phases)


@dataclass(frozen=True)
class Boundary:
    """Source columns and phrases used to recognize one timeline boundary."""

    fields: tuple[str, ...]
    phrases: tuple[str, ...]


@dataclass(frozen=True)
class ExtractionConfig:
    """Validated parameters, missing tokens, boundary rules and extraction policies."""

    parameters: tuple[Parameter, ...]
    missing_tokens: frozenset[str]
    strict_columns: bool
    timestamp_fields: tuple[str, ...]
    boundaries: dict[str, Boundary]
    operation_mode: str = "combined"
    postoperative_mode: str = "last"
    admission_consistency: str = "if_present"
    file_grouping: str = DEFAULT_GROUPING


def load_config(path: str | Path) -> ExtractionConfig:
    """Read and validate typed phase, parameter and boundary settings without reading clinical input rows."""
    path = Path(path)

    if not path.is_file():
        raise FileNotFoundError(f"Parameter configuration not found: {path}")

    parser = configparser.ConfigParser(
        interpolation=None,
        strict=True,
    )
    parser.optionxform = str

    with path.open(
        "r",
        encoding="utf-8-sig",
    ) as stream:
        parser.read_file(stream)

    if "settings" not in parser:
        raise ValueError("Missing [settings] section")

    missing = frozenset(
        value.casefold()
        for value in _items(
            parser.get(
                "settings",
                "missing_tokens",
                fallback="NA,N/A,null,None,nan",
            )
        )
    ) | {""}

    strict = parser.getboolean(
        "settings",
        "strict_columns",
        fallback=False,
    )

    def choice(name: str, values: tuple[str, ...], default: str) -> str:
        """Normalize a structural choice and reject values outside its allowlist."""
        value = parser.get("settings", name, fallback=default).strip().casefold()
        if value not in values:
            raise ValueError(f"{name} must be one of {', '.join(values)}")
        return value

    operation_mode = choice("operation_mode", ("independent", "combined"), "combined")
    postoperative_mode = choice("postoperative_mode", ("last", "each", "combined", "first"), "last")
    if postoperative_mode == "first" and operation_mode != "independent":
        raise ValueError("postoperative_mode = first requires operation_mode = independent")
    admission_consistency = choice("admission_consistency", ("if_present", "strict"), "if_present")
    file_grouping = choice("file_grouping", GROUPING_POLICIES, DEFAULT_GROUPING)

    timestamp_fields = _items(
        parser.get(
            "timestamps", "fields", fallback="unixtime, datetime, timestamp, time"
        )
    )

    if not timestamp_fields:
        raise ValueError("At least one timestamp field is required")

    boundaries: dict[str, Boundary] = {}

    for name in (
        "operation_start",
        "operation_end",
        "postoperative_end",
        "admission_start",
        "admission_end",
    ):
        section = f"boundary.{name}"

        if section not in parser:
            boundaries[name] = Boundary((), ())
            continue

        fields = _items(parser.get(section, "fields"))
        phrases = _items(parser.get(section, "phrases"))

        if bool(fields) != bool(phrases):
            raise ValueError(f"[{section}] requires both fields and phrases")

        if name in ("operation_start", "operation_end") and not fields:
            raise ValueError(f"[{section}] cannot be empty")

        boundaries[name] = Boundary(
            fields=fields,
            phrases=phrases,
        )

    parameters: list[Parameter] = []
    seen: set[str] = set()

    for section in parser.sections():
        if not section.startswith("parameter."):
            continue

        identifier = section.removeprefix("parameter.").strip()

        if not identifier or identifier in seen:
            raise ValueError(f"Invalid or duplicate parameter ID: {identifier}")

        seen.add(identifier)

        phases = tuple(
            phase.casefold()
            for phase in _items(parser.get(section, "phase", fallback="none"))
        )

        if not phases:
            raise ValueError(f"No phases configured for {identifier}")

        if phases == ("none",):
            phases = ("unphased",)
        if "unphased" in phases and len(phases) != 1:
            raise ValueError(
                f"{identifier}: unphased cannot be combined with a clinical phase"
            )
        invalid_phases = set(phases) - set(EXTRACTION_SCOPES)

        if invalid_phases:
            raise ValueError(
                f"Invalid phases for {identifier}: {sorted(invalid_phases)}"
            )

        if len(phases) != len(set(phases)):
            raise ValueError(f"Duplicate phases for {identifier}")

        # Store phases in their chronological order.
        ordered_phases = tuple(phase for phase in EXTRACTION_SCOPES if phase in phases)

        kind = (
            parser.get(
                section,
                "type",
            )
            .strip()
            .casefold()
        )

        if kind not in TYPES:
            raise ValueError(f"Invalid type for {identifier}: {kind}")

        fields = _items(parser.get(section, "source_fields"))

        derive = parser.get(section, "derive", fallback="none").strip().casefold()
        if derive != "none":
            from src.preprocessing.parameters.derivation import get_derivation

            get_derivation(derive)
        if not fields and derive == "none":
            raise ValueError(f"No source fields for {identifier}")

        timed = parser.getboolean(
            section,
            "timed",
            fallback=True,
        )

        # Untimed observations cannot be reliably assigned
        # to more than one clinical phase.
        if not timed and len(ordered_phases) > 1:
            raise ValueError(f"{identifier}: multiple phases require timed=true")

        # Untimed static values are treated as preoperative
        # patient characteristics.
        if (
            not timed
            and ordered_phases not in (("preoperative",), ("unphased",))
            and derive != "operation_duration"
        ):
            raise ValueError(
                f"{identifier}: timed=false is supported "
                "only for preoperative parameters"
            )

        if ordered_phases == ("unphased",) and derive != "none":
            raise ValueError(
                f"{identifier}: derivations require an explicit clinical phase"
            )
        parameters.append(
            Parameter(
                id=identifier,
                phases=ordered_phases,
                source_fields=fields,
                type=kind,
                unit=parser.get(
                    section,
                    "unit",
                    fallback="",
                ).strip(),
                timed=timed,
                derive=derive,
                derive_options=tuple(
                    (k, v.strip())
                    for k, v in parser.items(section)
                    if k
                    not in {"phase", "source_fields", "type", "unit", "timed", "derive"}
                ),
            )
        )

    if not parameters:
        raise ValueError("No [parameter.*] sections found")

    if any(p.phases != ("unphased",) for p in parameters):
        if "timestamps" not in parser:
            raise ValueError("Missing [timestamps] section")
        for name in ("operation_start", "operation_end"):
            if not boundaries[name].fields:
                raise ValueError(f"Missing or empty [boundary.{name}]")

    by_id = {parameter.id: parameter for parameter in parameters}
    from src.preprocessing.parameters.derivation import validate_derivation

    for parameter in parameters:
        validate_derivation(parameter, by_id)
    return ExtractionConfig(
        parameters=tuple(parameters),
        missing_tokens=missing,
        strict_columns=strict,
        timestamp_fields=timestamp_fields,
        boundaries=boundaries,
        operation_mode=operation_mode,
        postoperative_mode=postoperative_mode,
        admission_consistency=admission_consistency,
        file_grouping=file_grouping,
    )
