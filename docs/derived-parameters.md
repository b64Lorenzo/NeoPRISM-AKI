# Deterministic derived parameters

Derivations are patient-local formulas, **not statistical imputation**. Recorded values win; unavailable inputs remain missing. Statistical transforms belong after the patient split.

```mermaid
flowchart LR
  P[INI parameter / derive_options] --> V[Validate explicit references and units]
  V --> O[Patient-local observations / boundaries]
  O --> R[Registered formula]
  R --> D[DerivedValue or None]
  D --> E[Preserve observations / export provenance]
```

## Built-ins

| Method | Inputs / result / limits |
|---|---|
| `bmi` | `weight_kg / height_m²`; latest valid timed readings in the applicable preoperative interval, otherwise a unique untimed value. No postoperative inputs; existing BMI is retained |
| `operation_duration` | Completed operation duration or sum of completed operations; no interoperative gaps. Missing/invalid boundaries leave it missing |

BMI needs explicit, distinct `weight_parameter_id` and `height_parameter_id`, `weight_unit`, `height_unit`, and output `unit`. Dependencies must be preoperative numeric parameters. Source and declared units must agree when the dependency declares a unit; no clinical header or source unit is guessed. Example uses synthetic source names:

```ini
[parameter.weight]
phase = preoperative
source_fields = synthetic_weight
type = numeric
unit = kg
timed = true

[parameter.height]
phase = preoperative
source_fields = synthetic_height
type = numeric
unit = cm
timed = true

[parameter.bmi]
phase = preoperative
source_fields =
type = numeric
unit = kg/m^2
timed = false
derive = bmi
weight_parameter_id = weight
height_parameter_id = height
weight_unit = kg
height_unit = cm
```

Supported BMI conversions are `kg|g|lb` and `m|cm|in`; they do not verify the real source units. Output unit is required and must be `kg/m^2` (accepted spelling variants are checked by the parser). For a selected operation, timed inputs are bounded by that operation's local preoperative interval; canonical patient-level derivation uses before-first-operation history. No later episode is inferred from filenames or missing measurements. Origin: `derived_bmi_from_weight_height`.

`operation_duration` requires `phase = intraoperative`, `type = numeric`, `timed = false`, `derive = operation_duration`, and an explicit output unit: `minutes|min|hours|h|days|d`. `source_fields` may be empty. A selected-operation view uses that episode's boundaries; the canonical patient result sums completed operation durations, excluding gaps. It is unavailable before operation completion. Anesthesia/OR duration is not automatically incision-to-closure duration. Origin: `derived_operation_duration`.

## Extend the registry

1. Register `@register("my_method")` in `src/preprocessing/parameters/derivation.py`.
2. Implement `(context: DerivationContext, parameter: Parameter) -> DerivedValue | None` with a meaningful docstring and method-specific validation.
3. Read only `context.rows`/`context.boundaries`; return `None` for insufficient evidence and reject invalid units/nonfinite results. Register names, never execute INI expressions or dynamically import untrusted names.
4. Test precedence, missing inputs, conversion, phase/operation ownership and provenance. Multiple passes support chains; cycles without independent evidence remain unresolved.

Exports retain `source_field`, `value_origin` and `operation_id`. Blank `time_minutes` means untimed, not zero. See the [phase/view contract](parameter-extraction.md). Formulas and source mappings still require clinical review.
