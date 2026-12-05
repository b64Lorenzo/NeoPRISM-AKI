# Plotting and patient dashboards

Plotting consumes **extracted** phase CSVs and authoritative `operations.csv`; `summary.csv` supplies patient summaries/legacy fallback. It never redetects boundaries from raw records or the last chart point. Re-extract after changing sources, boundaries or derivations.

```bash
uv run python -m src.cli plotting --config path/to/reviewed-plotting.ini
```

## Independent selection

```mermaid
flowchart LR
  C[Extraction catalog / phase observations] --> G[General selection]
  C --> M[Missingness selection]
  C --> A[Availability selection]
  C --> V[Value-heatmap selection]
  G --> D[Distributions / timelines / dashboards]
  M --> MH[heatmaps/missingness.html]
  A --> AH[heatmaps/availability.html]
  V --> VH[heatmaps/values.html]
```

| INI section | Selects / interpretation |
|---|---|
| `[selection]` | General plot/dashboard parameters and phases; shared patient filter |
| `[missingness]` | Own `parameter_ids` **and** `phases`; numeric/categorical presence |
| `[parameter_availability]` | Own IDs/phases; same presence criterion, independent view |
| `[value_heatmaps]` | Own IDs/phases, numeric/timeseries only; configured aggregation, per-column min–max display scaling |

```ini
[missingness]
enabled = true
parameter_ids = age, sex, bmi
phases = preoperative

[value_heatmaps]
enabled = true
parameter_ids = bmi, kreatinine
phases = preoperative, postoperative
aggregation = patient_mean
```

IDs are illustrative catalog names, not automatic mappings. For these three independent plots, omitted/`all` phases means all three clinical phases—not `[selection] phases`. `all` IDs selects eligible catalog parameters; empty/unknown IDs, mixing `all` with IDs/phases, duplicate/unknown phases or no eligible pairs fails. Multiphase parameters appear per selected phase.

**Present** means at least one valid extracted observation for a patient/parameter/phase. Derived values count; inspect `value_origin`. Missingness does not distinguish an absent raw column, invalid measurement or unavailable phase boundary. No numeric values remain missing, never filled; hover retains original aggregated values. Heatmap scaling is descriptive, not model preprocessing.

## Individual HTML

`[patient_dashboards] enabled=true`, `output_directory`, `include_plotlyjs` control one HTML per patient, separate from cohort study plots. Timelines use the common minute clock and indexed operation windows, alongside timed `epic_event` rows, attributes and phase/event tables. Missing ends remain unavailable. Count-only `patient_events_summary.csv` cannot recreate event timing.

Troubleshoot missing values at their owner:

- BMI: extracted dependencies/units and `value_origin`; duration: completed boundaries and intraoperative selection.
- Boundaries: `operations.csv`, then legacy summary metadata—not the last chart point.
- Events: timed `parameter_id=epic_event` extraction rows, not frequency counts.
- Different values: compare aggregation and selected phases; extra columns: replace `all` with explicit IDs.

Dashboards retain identifiers/clinical observations even without calendar dates. Keep them private; absence on a chart is not a clinical finding. See [extraction](parameter-extraction.md) and [derivations](derived-parameters.md).
