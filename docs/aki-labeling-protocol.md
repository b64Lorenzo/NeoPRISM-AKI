# AKI labels and recorded outcomes

**Research-only.** Software does not clinically adjudicate outcomes; external labels are supplied adjudications.

- Definitions follow the project paper, §3.2, eqs. (4)–(9), pp. 16–18. Its 72 hours after live completion is one candidate study design, distinct from KDIGO criterion-specific intervals—not a validated project protocol.
- NIDDK source: Zappitelli et al., *Developing a neonatal acute kidney injury research definition: a report from the NIDDK neonatal AKI workshop*, *Pediatric Research* 82 (2017), 569–573, Table 1, p. 571, [doi:10.1038/pr.2017.136](https://doi.org/10.1038/pr.2017.136). This workshop report does not validate the project's configurable postoperative window.

## Targets and coding

| Field | Values | Meaning |
|---|---|---|
| `B_i` | `0`, `1`, blank | Recorded renal bit: no AKI / AKI / unknown |
| `D_i` | `0`, `1`, blank | Recorded mortality bit: no death in horizon / death in horizon / unknown |
| `G_i` | `0`, `1`, blank | Recorded favourable-outcome bit |
| `aki_label` | `-1`, `+1`, blank | Signed `B_i`: No AKI / AKI / unknown |
| `mortality_label` | `-1`, `+1`, blank | Signed `D_i`: No mortality / mortality / unknown |
| `favourable_label` | `-1`, `+1`, blank | Signed `G_i`: unfavourable / favourable / unknown |
| `aki_stage` | `0`–`3`, blank | Ordinal maximum stage / unknown; separate from `B_i` |

Recorded bits are not probabilities. Signed model columns map bit `0 → -1`, bit `1 → +1`; unknown stays blank. Model targets are the signed `*_label` fields and `aki_stage`, not the raw `B_i`/`D_i`/`G_i` columns.

- `B_i = 1` when qualifying postoperative AKI is established, even if maximum severity is unknown.
- In strict/evidence-derived mode, `B_i = 0` only when adequate evidence establishes no AKI. Strict creatinine-derived negatives require reviewed negative-coverage evidence; provisional binary negatives are not equivalent to adequate follow-up. External labels are treated as supplied adjudications, not independently verified by the software.
- `D_i = 1` for verified death in the inclusive indexed-operation window `[operation_start, operation_end + mortality_window]`; reviewed intraoperative death also gives `1` when a horizon is configured.
- `D_i = 0` only when survival is verified through that deadline. Otherwise `D_i` is unknown.
- `G_i = 0` if `B_i = 1` or `D_i = 1`; `G_i = 1` only if both are `0`; otherwise it is unknown. A known adverse bit can therefore determine `G_i` while the other bit is unknown.

Favourability means survival without postoperative AKI under the configured horizons; it does not mean absence of all surgical complications. For an operation-indexed target, intraoperative death makes that operation's postoperative renal target non-assessable. Patient-only external labels remain patient-level and are not copied to episodes; their renal target is non-assessable when every indexed operation is classified as an intraoperative death. Later death does not erase established AKI.

## Creatinine-only assessment

Automatic assessment uses serum creatinine only. It does not implement urine-output/anuria or renal-replacement-therapy criteria, gestational/maternal adjustments, or the KDIGO 7-day relative-rise criterion. It checks the supplied follow-up endpoint against the configured observation window, but cannot verify that clinical records are complete.

In strict/evidence-derived mode for live-completed operations, eligible samples begin at operation end and stop at the renal horizon, reliable-follow-up endpoint, and any exclusive postoperative cap, explicit transition or verified death. An observed trigger can establish `B_i = 1` before maximum severity or full follow-up is known. `B_i = 0` requires reviewed adequate negative evidence and reliable follow-up through the effective endpoint: the earlier of the configured renal horizon and any applicable cap or death. Shorter follow-up leaves the negative target unknown. A submaximal `aki_stage` additionally requires maximum ascertainment through that endpoint; observed stage `3` establishes the maximum severity. The software validates timestamps and flags, not clinical completeness.

For `labels.kind = binary` with `labels.source = creatinine`, `clinical_aki.window_hours` may be omitted for provisional labels. A qualifying observed trigger yields `B_i = 1`; with a valid baseline and no observed trigger, `B_i = 0` is provisional and does not establish adequate follow-up or ordinal stage `0`. Missing baseline or postoperative samples leave the target unknown. The mode uses available postoperative samples until the operation's configured cap/transition, the reviewed renal-follow-up endpoint when supplied, or verified death; without a criterion horizon or cap, it does not imply a fixed observation interval. Measurements at or after verified death are excluded in both strict and provisional modes.

A next operation's start is an exclusive observation boundary for the preceding operation, but an inferred start alone does not establish a verified negative-censoring endpoint. Without an explicit/verified transition or evidence through the configured renal horizon, negative `B_i` and submaximal stage remain unknown.

The configured intraoperative-baseline option defaults to false. When enabled, eligible intraoperative values join the reference set, so an intraoperative-to-postoperative rise can satisfy the 48-hour absolute-rise trigger. With `previous_lowest`, earlier eligible postoperative values may also lower later reference values.

| Stage | Implemented software trigger |
|---|---|
| 1 | At least `1.5×` the selected baseline, or a rise of at least `0.3 mg/dL` across eligible timed reference/postoperative observations no more than 48 hours apart; intraoperative references are included only when configured |
| 2 | At least `2×` baseline |
| 3 | At least `3×` the selected baseline, or an absolute value of `2.5 mg/dL` (`neonatal_2017`) / `4.0 mg/dL` (`kdigo_2012`); the absolute threshold can establish stage 3 without a selected baseline |

For strict automatic `aki_stage = 0`, at least one eligible postoperative sample and a valid selected reference are required; no trigger may be crossed, and adequate negative evidence, maximum ascertainment and reliable follow-up through the effective endpoint must be recorded. A qualifying `0.3 mg/dL` rise or absolute stage-3 threshold can establish `B_i = 1` without a ratio baseline. An observed positive trigger can establish `B_i = 1` while `aki_stage` remains unknown. Stage `3` establishes the maximum ordinal stage.

Creatinine-based derivation requires explicit `creatinine_parameter_id`, `creatinine_unit`, `threshold_profile`, and `baseline_strategy`; strict/evidence-derived labels also require `window_hours`, while provisional binary labels may omit it. These clinical assumptions have no defaults. Put `[labels] source` and these `[clinical_aki]` settings in the input-builder INI (`config/inputsModel.ini` by default; template: `config/inputsModel.example.ini`), not in `config/parameters.ini` or `config/models.example.ini`. For example:

```ini
; File: config/inputsModel.ini (creatinine-derived label excerpt)
[labels]
source = creatinine
kind = binary
column = aki_label

[clinical_aki]
creatinine_parameter_id = kreatinine
creatinine_unit = umol/L
baseline_strategy = preoperative_last
; Strict/evidence-derived example. This may be omitted for provisional binary labels.
window_hours = 72
threshold_profile = neonatal_2017
include_intraoperative_baseline = false
```

Supported input units are `umol/L` (converted by 88.4) and `mg/dL`. The implementation checks units only for positive, finite numeric creatinine observations used in derivation, not for every extracted row. Baselines are `preoperative_last`, `preoperative_min`, or `previous_lowest`; the latter can use earlier postoperative values. The code does not verify that source mappings, timing or clinical choices are appropriate.

A configurable 72-hour renal window is project behavior, **not validated by the cited NIDDK workshop report**. Review all mappings, criteria, coverage and follow-up with qualified clinicians; synthetic tests establish software behavior only.

## Mortality evidence

`[outcomes] mortality_window_hours` has **no default**. Set it in the input-builder INI: the CLI default is `config/inputsModel.ini`, with `config/inputsModel.example.ini` as the checked-in template. Do not put it in `config/parameters.ini` (extraction settings) or `config/models.example.ini` (classifier settings). It must be finite and positive to derive `D_i`; without it, `D_i` remains unknown, even when evidence is present. Mortality and renal horizons are independent: the renal transition does not shorten the mortality window. `G_i` follows the rules above.

The workbook lists `q_umcg_aki_marco.adm_deceased` as a candidate secondary target for postoperative 30-day mortality, but it is not mapped to a mortality target in the checked-in configuration. A synthetic extraction test verifies the generic extractor can preserve it as a raw, unphased field when explicitly configured; its endpoint scope and horizon are unverified. Do not map this flag to `D_i` or `mortality_label` until the source definition confirms whether it means ICU/admission mortality or death within 30 days, and how the event is anchored to the indexed operation. A genuine 30-day endpoint needs an explicit 30-day definition or verified death timing relative to the operation. Until then, leave mortality unknown rather than infer a negative from a missing flag or an unverified horizon.

Example excerpt for **`config/inputsModel.ini`**:

```ini
[outcomes]
; Hours after the indexed operation ends; no implicit default.
mortality_window_hours = 24
; Reviewed evidence keyed by patient_id and operation_id.
evidence_csv = examples/aki-labels/reviewed-outcome-evidence.csv
```

The evidence path above is synthetic. For a real analysis, use a reviewed evidence file matching the operation metadata being assessed; a configured horizon alone does not establish vital status.

An optional `[outcomes] evidence_csv` contains reviewed, operation-keyed evidence on the shared extraction clock (minutes):

| Column | Meaning |
|---|---|
| `patient_id`, `operation_id` | Episode key; operation ID is a positive canonical integer |
| `termination` | `live`, `intraoperative_death`, or `unknown` |
| `renal_followup_end_minutes` | End of reliable renal follow-up |
| `renal_negative_adequate` | `true`, `false`, or blank: reviewed adequacy for a negative renal classification |
| `renal_maximum_ascertained` | `true`, `false`, or blank: whether maximum renal severity is known |
| `verified_death_minutes` | Verified death time |
| `survival_verified_through_minutes` | Last time survival is verified |
| `provenance` | Required review/source note for each row |

The CSV requires this exact unique schema. Non-finite times, contradictory claims, duplicate/unknown episode keys and missing provenance fail validation. A configured but missing file fails; an absent episode row means unknown, never negative. Evidence flags must be literal `true`, `false`, or blank.

See the [synthetic AKI-label examples](../examples/aki-labels/README.md) for binary versus ordinal label files and a worked 24-hour mortality timeline, including the inclusive deadline and insufficient-follow-up cases. The example IDs/times are fabricated and do not establish clinical validity.

## Sources and repeated operations

- External AKI input accepts a signed binary label or an ordinal stage (`0`–`3`). A binary label does not invent an ordinal stage; a supplied stage maps to its binary AKI bit.
- `last` selects the final operation result; an unknown episode result does not fall back to an earlier one. This does not select or rewrite a patient-only external adjudication.
- `each` keeps operation-specific results and requires independent extraction views; external/override/consensus labels must include `operation_id`.
- `combined` combines per-operation results after episode assessment: each binary bit is `1` if any episode is `1`, `0` only if every episode is `0`, and unknown otherwise. Maximum severity is known only if every episode is staged or an observed stage `3` establishes the maximum. `G_i` is then derived from the combined bits.
- An external label file without `operation_id` contains patient-only adjudications. The configured source policy resolves them at patient level; they are never broadcast to episode rows, and `each` rejects this input shape. If every indexed operation is classified as an intraoperative death, the patient-level renal target is non-assessable.
- `operation_labels.csv` retains episode targets and evidence as a sidecar, separate from the model matrix.

See [model inputs](model-inputs-and-labels.md) for matrix columns and [classification](classification-models.md) for model target support. No output is a calibrated clinical risk or a validated clinical assessment.
